"""
SummAct model for GUI intent prediction — strict reproduction of original weighted loss.

Original SummAct training loop (train.py lines 290-314):
  1. Tokenize query_input + summary as a single sequence
  2. Labels: mask query_input part with -100, keep summary tokens
  3. weight_idxs: binary mask (batch, seq_len, vocab_size) marking action-related token IDs
  4. Loss per token = CE(logits, labels) * weight[labels]
     where weight[t] = action_weight if token_id t is action-related, else 1.0

Key: weight_idxs marks VOCABULARY IDs that appear in action descriptions / sub-intentions.
     When the model must predict one of those tokens, the loss is upweighted.
"""

import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM


class SummActModel(nn.Module):
    """
    Causal LM with SummAct weighted cross-entropy loss.

    Matches the original BMTrain implementation exactly:
    - weight_idxs: per-position vocabulary mask
    - action_weight multiplies loss when predicting action-related tokens
    """

    def __init__(
        self,
        model_name_or_path: str,
        max_seq_length: int = 2048,
        max_target_length: int = 128,
        action_weight: float = 2.0,
    ):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_seq_length = max_seq_length
        self.max_target_length = max_target_length
        self.action_weight = action_weight

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, local_files_only=True, trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = (
                self.tokenizer.eos_token if self.tokenizer.eos_token_id is not None
                else self.tokenizer.unk_token
            )
        self.tokenizer.truncation_side = "left"
        self.tokenizer.padding_side = "left"

        self.causal_lm = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, local_files_only=True, trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        self.causal_lm.config.pad_token_id = self.tokenizer.pad_token_id

        self.pad_token_id = self.tokenizer.pad_token_id
        self.eos_token_id = self.tokenizer.eos_token_id

    # ================================================================
    # PromptIterableDataset equivalent: tokenize + build weight_idxs
    # ================================================================

    def _extract_action_token_ids(self, query_texts: list) -> set:
        """
        Extract token IDs from action descriptions and sub-intention sections
        in the query text. These form the action-related vocabulary for weighting.

        Original SummAct computes weight_idxs in PromptIterableDataset by
        matching tokens in the '## Actions' and '## Sub-intentions' sections.
        """
        action_token_ids = set()
        import re

        for query in query_texts:
            # Find text between "## Actions" header and "## Sub-intentions" header
            # or between "## Actions" and the end of prompt
            pattern = r'## Actions \(Each line is one action\):\n(.*?)(?=## Sub-intentions|\Z)'
            match = re.search(pattern, query, re.DOTALL)
            if match:
                actions_text = match.group(1)
                # Tokenize each action line
                for line in actions_text.split('\n'):
                    line = line.strip()
                    if line.startswith('- '):
                        line = line[2:]
                    if line:
                        ids = self.tokenizer.encode(line, add_special_tokens=False)
                        action_token_ids.update(ids)

            # Also capture sub-intention steps
            pattern2 = r'## Sub-intentions summarised from these actions:\n(.*?)(?=\n\n|\Z)'
            match2 = re.search(pattern2, query, re.DOTALL)
            if match2:
                steps_text = match2.group(1)
                for line in steps_text.split('\n'):
                    line = line.strip()
                    if line.startswith('- '):
                        line = line[2:]
                    if line:
                        ids = self.tokenizer.encode(line, add_special_tokens=False)
                        action_token_ids.update(ids)

        return action_token_ids

    def _build_tensors(self, queries: list, summaries: list):
        """
        Tokenize query+summary pairs and build weight_idxs.

        Returns: input_ids, attention_mask, labels, weight_idxs
        where weight_idxs has shape (batch, seq_len, vocab_size).

        Matches original PromptIterableDataset + collator behavior.
        """
        pad_id = self.pad_token_id
        eos_id = self.eos_token_id
        vocab_size = len(self.tokenizer)

        # Model vocab size (may differ from tokenizer vocab, e.g. Qwen2.5)
        model_vocab_size = self.causal_lm.config.vocab_size

        # Step 1: extract action-related token IDs from all queries in the batch
        action_token_ids = self._extract_action_token_ids(queries)

        # Step 2: tokenize each sample
        all_input_ids = []
        all_labels = []
        all_weight_idxs = []  # list of (seq_len, model_vocab_size) tensors

        for query, summary in zip(queries, summaries):
            query_ids = self.tokenizer(
                query, add_special_tokens=False, truncation=True,
                max_length=self.max_seq_length - self.max_target_length,
            ).input_ids
            summary_ids = self.tokenizer(
                summary, add_special_tokens=False, truncation=True,
                max_length=self.max_target_length,
            ).input_ids
            if eos_id is not None:
                summary_ids = summary_ids + [eos_id]

            full_ids = query_ids + summary_ids
            query_len = len(query_ids)

            # Truncate from left if needed (tail truncation matching original)
            if len(full_ids) > self.max_seq_length:
                over = len(full_ids) - self.max_seq_length
                full_ids = full_ids[over:]
                query_len = max(0, query_len - over)

            # Labels: mask query part
            labels = full_ids.copy()
            labels[:query_len] = [-100] * query_len

            # weight_idxs: binary (seq_len, model_vocab_size)
            # Mark positions where corresponding vocab ID is action-related
            seq_len = len(full_ids)
            weight = torch.zeros(seq_len, model_vocab_size, dtype=torch.bool)
            tokenizer_vocab_size = len(self.tokenizer)
            for token_id in action_token_ids:
                if 0 <= token_id < model_vocab_size:
                    weight[:, token_id] = True

            all_input_ids.append(full_ids)
            all_labels.append(labels)
            all_weight_idxs.append(weight)

        # Step 3: pad to max length in batch
        max_len = max(len(ids) for ids in all_input_ids)

        def pad_to(seq, pad_val):
            return seq + [pad_val] * (max_len - len(seq))

        batch_input_ids = torch.tensor([pad_to(ids, pad_id) for ids in all_input_ids], dtype=torch.long)
        batch_attention_mask = torch.tensor(
            [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in all_input_ids], dtype=torch.long
        )
        batch_labels = torch.tensor([pad_to(lbl, -100) for lbl in all_labels], dtype=torch.long)

        # Pad weight_idxs: (batch, max_len, model_vocab_size)
        batch_weight_idxs = torch.zeros(len(queries), max_len, model_vocab_size, dtype=torch.bool)
        for i, w in enumerate(all_weight_idxs):
            batch_weight_idxs[i, :w.size(0), :] = w

        device = self.device
        return (
            batch_input_ids.to(device),
            batch_attention_mask.to(device),
            batch_labels.to(device),
            batch_weight_idxs.to(device),
        )

    # ================================================================
    # Training forward — exact original weighted loss
    # ================================================================

    def forward(self, queries=None, summaries=None):
        """Training: weighted NTP loss. Inference: generate."""
        if summaries is not None:
            return self._training_forward(queries, summaries)
        return self.generate_intents(queries)

    def _training_forward(self, queries, summaries):
        """
        Exact reproduction of original SummAct finetune loss (train.py:290-314).

        Original code:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            shift_logits = shift_logits.view(-1, len(tokenizer))
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            ntp_loss = loss_func(shift_logits, shift_labels)

            sample_specific_weights = torch.ones_like(shift_logits)
            weight_idxs = weight_idxs[:, 1:, :].contiguous()
            weight_idxs = weight_idxs.view(-1, weight_idxs.size(-1))
            sample_specific_weights[weight_idxs==1] = args.action_weight
            sample_specific_weights = sample_specific_weights[
                torch.arange(sample_specific_weights.size(0)), shift_labels
            ]
            ntp_loss = (ntp_loss * sample_specific_weights).mean()
        """
        input_ids, attention_mask, labels, weight_idxs = self._build_tensors(queries, summaries)

        outputs = self.causal_lm(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (batch, seq_len, vocab_size)

        # Shift for next-token prediction
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Flatten
        vocab_size = shift_logits.size(-1)
        shift_logits = shift_logits.view(-1, vocab_size)
        shift_labels = shift_labels.view(-1).to(shift_logits.device)

        # Per-token cross-entropy (reduction='none' for weighting)
        loss_fct = nn.CrossEntropyLoss(reduction='none', ignore_index=-100)
        ntp_loss = loss_fct(shift_logits, shift_labels)  # (N,)

        # --- Weighted loss: exact original pattern ---
        sample_specific_weights = torch.ones_like(shift_logits)  # (N, vocab_size)
        weight_idxs = weight_idxs[:, 1:, :].contiguous()  # shift to align
        weight_idxs = weight_idxs.view(-1, weight_idxs.size(-1))  # (N, vocab_size)
        sample_specific_weights[weight_idxs == 1] = self.action_weight
        # Select weight for the actual label token at each position
        sample_specific_weights = sample_specific_weights[
            torch.arange(sample_specific_weights.size(0), device=shift_labels.device),
            shift_labels,
        ]

        weighted_loss = (ntp_loss * sample_specific_weights).mean()
        return weighted_loss

    # ================================================================
    # Inference — same as original inference.py
    # ================================================================

    @torch.no_grad()
    def generate_intents(
        self, queries,
        num_beams=1, do_sample=False, temperature=0.7, top_p=0.9,
    ):
        """
        Generate intent summaries. Matches original inference.py generation.

        Original inference prompt format:
            "User: {query_input}\nAgent:"
        """
        pad_id = self.pad_token_id
        eos_id = self.eos_token_id

        # Format prompt like original inference.py line 65:
        # test_prompt = f"User: {query_inputs}\nAgent:"
        prompts = [f"User: {q}\nAgent:" for q in queries]

        max_prompt_len = max(1, self.max_seq_length - self.max_target_length)

        input_id_list = []
        for p in prompts:
            ids = self.tokenizer(p, add_special_tokens=False, truncation=True,
                                max_length=max_prompt_len).input_ids
            input_id_list.append(ids)

        max_len = max(len(ids) for ids in input_id_list) if input_id_list else 0

        def pad_left(seq, val):
            return [val] * (max_len - len(seq)) + seq

        input_ids = torch.tensor(
            [pad_left(ids, pad_id) for ids in input_id_list], dtype=torch.long
        ).to(self.device)
        attention_mask = torch.tensor(
            [pad_left([1] * len(ids), 0) for ids in input_id_list], dtype=torch.long
        ).to(self.device)

        if max_len == 0:
            return ["" for _ in queries]

        gen_kwargs = dict(
            input_ids=input_ids, attention_mask=attention_mask,
            max_new_tokens=self.max_target_length,
            pad_token_id=pad_id, eos_token_id=eos_id,
        )
        if do_sample:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        elif num_beams > 1:
            gen_kwargs.update(num_beams=num_beams, early_stopping=True,
                              no_repeat_ngram_size=2, length_penalty=1.0)
        else:
            gen_kwargs.update(do_sample=False)

        gen_ids = self.causal_lm.generate(**gen_kwargs)

        # Extract only the generated part (after prompt)
        results = []
        for i in range(gen_ids.size(0)):
            completion_ids = gen_ids[i, max_len:].tolist()
            text = self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
            # Extract [SUMMARY] part like original inference.py line 91:
            # response = pred.split("[SUMMARY]")[-1].replace('</s>','').strip()
            if "[SUMMARY]" in text:
                text = text.split("[SUMMARY]")[-1].strip()
            results.append(text)
        return results
