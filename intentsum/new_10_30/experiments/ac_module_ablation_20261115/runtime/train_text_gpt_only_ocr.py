import os
os.environ["http_proxy"] = "http://127.0.0.1:1239"
os.environ["https_proxy"] = "http://127.0.0.1:1239"

import csv
import json
import random
import time
import argparse
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset, text_collate_fn
from training_data import (
    add_data_arguments, build_training_datasets, configure_androidworld_defaults,
    inference_paths, save_run_config,
)


def _safe_model_tag(model_name_or_path: str) -> str:
    return model_name_or_path.replace("/", "_")


def _compact_model_tag(model_name_or_path: str) -> str:
    tag = os.path.basename(model_name_or_path.rstrip("/"))
    return _safe_model_tag(tag) if tag else "gpt_model"


class Text2IntentGPT2Only(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        max_source_length: int = 1024,
        max_target_length: int = 64,
        prompt_suffix: str = "",
    ):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            local_files_only=True,
        )

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.unk_token
            else:
                self.tokenizer.pad_token = self.tokenizer.eos_token

        self.tokenizer.truncation_side = "left"
        self.tokenizer.padding_side = "left"

        self.causal_lm = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            local_files_only=True,
        )
        self.causal_lm.config.pad_token_id = self.tokenizer.pad_token_id

        self.eos_token_id = self.tokenizer.eos_token_id
        self.max_target_length = max_target_length
        self.max_context_length = int(getattr(self.causal_lm.config, "n_positions", 1024))
        self.max_source_length = min(max_source_length, self.max_context_length)
        self.prompt_suffix = prompt_suffix

    def _normalize_intent_text(self, text: str) -> str:
        text = text.strip().strip("\"'`")
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[.。!！?？;；]+$", "", text)
        return text

    def _format_prompt(self, raw_input: str) -> str:
        return (
            "You are an intent extractor for mobile UI trajectories.\n"
            "Given OCR-based GUI history, predict the user's high-level intent.\n"
            "Rules:\n"
            "1) Output exactly one short intent sentence.\n"
            "2) Do not output explanation, steps, or extra text.\n"
            "3) Keep meaning faithful to the history.\n\n"
            "GUI History:\n"
            f"{raw_input}\n\n"
            "Intent:"
        )

    def _build_training_tensors(self, input_texts, target_texts):
        pad_id = self.tokenizer.pad_token_id
        eos_id = self.eos_token_id
        max_total = min(self.max_source_length + self.max_target_length, self.max_context_length)

        all_input_ids = []
        all_attention_mask = []
        all_labels = []
        for inp, tgt in zip(input_texts, target_texts):
            prompt = self._format_prompt(inp) + self.prompt_suffix
            tgt = self._normalize_intent_text(tgt)

            prompt_ids = self.tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_source_length,
            ).input_ids
            target_ids = self.tokenizer(
                tgt,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_target_length,
            ).input_ids
            if eos_id is not None:
                target_ids = target_ids + [eos_id]

            input_ids = prompt_ids + target_ids
            prompt_len = len(prompt_ids)

            if len(input_ids) > max_total:
                start = len(input_ids) - max_total
                input_ids = input_ids[start:]
                prompt_len = max(0, prompt_len - start)

            labels = input_ids.copy()
            if prompt_len > 0:
                labels[:prompt_len] = [-100] * prompt_len

            attention_mask = [1] * len(input_ids)

            all_input_ids.append(input_ids)
            all_attention_mask.append(attention_mask)
            all_labels.append(labels)

        max_len = max(len(x) for x in all_input_ids)

        def pad_to(seq, pad_value):
            return seq + [pad_value] * (max_len - len(seq))

        batch_input_ids = torch.tensor([pad_to(x, pad_id) for x in all_input_ids], dtype=torch.long)
        batch_attention_mask = torch.tensor(
            [pad_to(x, 0) for x in all_attention_mask], dtype=torch.long
        )
        batch_labels = torch.tensor([pad_to(x, -100) for x in all_labels], dtype=torch.long)

        return batch_input_ids.to(self.device), batch_attention_mask.to(self.device), batch_labels.to(self.device)

    @torch.no_grad()
    def generate_intents(
        self,
        input_texts,
        num_beams=4,
        do_sample=False,
        temperature=0.7,
        top_p=0.9,
    ):
        prompt_texts = [self._format_prompt(inp) + self.prompt_suffix for inp in input_texts]

        pad_id = self.tokenizer.pad_token_id
        eos_id = self.eos_token_id

        max_prompt_len = max(1, self.max_context_length - self.max_target_length)

        input_id_list = []
        attention_mask_list = []
        for prompt in prompt_texts:
            ids = self.tokenizer(
                prompt,
                add_special_tokens=False,
                truncation=True,
                max_length=max_prompt_len,
            ).input_ids
            input_id_list.append(ids)
            attention_mask_list.append([1] * len(ids))

        max_len = max(len(x) for x in input_id_list) if input_id_list else 0

        def pad_left(seq, value):
            return [value] * (max_len - len(seq)) + seq

        input_ids = torch.tensor([pad_left(x, pad_id) for x in input_id_list], dtype=torch.long).to(self.device)
        attention_mask = torch.tensor(
            [pad_left(x, 0) for x in attention_mask_list], dtype=torch.long
        ).to(self.device)

        if max_len == 0:
            return ["" for _ in input_texts]

        gen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.max_target_length,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )

        if do_sample:
            gen_kwargs.update(
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
            )
        elif num_beams > 1:
            gen_kwargs.update(
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=2,
                length_penalty=1.0,
            )
        else:
            gen_kwargs.update(do_sample=False)

        gen_ids = self.causal_lm.generate(**gen_kwargs)

        results = []
        for i in range(gen_ids.size(0)):
            start = max_len
            completion_ids = gen_ids[i, start:].tolist()
            text = self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
            results.append(text)
        return results

    def forward(self, input_texts, target_texts=None):
        if target_texts is not None:
            input_ids, attention_mask, labels = self._build_training_tensors(input_texts, target_texts)
            outputs = self.causal_lm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            return outputs.loss
        return self.generate_intents(input_texts)


def generate_predictions(model, input_texts, decode_mode, eval_do_sample, eval_num_beams, eval_temperature, eval_top_p):
    if decode_mode == "beam":
        return model.generate_intents(
            input_texts,
            num_beams=eval_num_beams,
            do_sample=False,
        )
    elif decode_mode == "greedy":
        return model.generate_intents(
            input_texts,
            num_beams=1,
            do_sample=False,
        )
    elif decode_mode == "sample":
        return model.generate_intents(
            input_texts,
            do_sample=eval_do_sample,
            temperature=eval_temperature,
            top_p=eval_top_p,
        )
    else:
        raise ValueError(f"unknown eval_decode: {decode_mode}")


def inference(save_dir, model_name, test_data_path, test_ocr_path, ocr_thresh,
              max_history_steps, top_k, compress_history, batch_size,
              eval_decode, eval_num_beams, eval_temperature, eval_top_p, eval_do_sample,
              dataset_mode="aitz", test_sample=-1, ocr_filter_strategy="anchor", alpha=0.5,
              checkpoint_path=None, output_dir=None, seed=42,
              max_source_length=1024, max_target_length=64, keep_debug_overlay=False):
    """After training, load best model, run inference, save predictions.json"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path, result_dir = inference_paths(save_dir, checkpoint_path, output_dir, dataset_mode)
    random.seed(seed)
    torch.manual_seed(seed)

    print(f"\nStarting inference phase...")
    print(f"Test original data: {test_data_path}")
    print(f"Test OCR data: {test_ocr_path}")

    test_dataset = OCRTextGUITrajectoryDataset(
        original_root=test_data_path,
        ocr_root=test_ocr_path,
        ocr_thresh=ocr_thresh,
        max_history_steps=max_history_steps,
        top_k=top_k,
        compress_history=compress_history,
        dataset_mode=dataset_mode,
        ocr_filter_strategy=ocr_filter_strategy,
        alpha=alpha,
        remove_debug_overlay=False if keep_debug_overlay else None,
    )

    if test_sample > 0 and test_sample < len(test_dataset):
        random.seed(seed)
        sampled_indices = random.sample(range(len(test_dataset)), test_sample)
        sampled_indices.sort()
        test_dataset = Subset(test_dataset, sampled_indices)
        print(f"Random test sampling: {test_sample} samples (seed={seed})")

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=text_collate_fn)
    print(f"Test samples: {len(test_dataset)}")

    model = Text2IntentGPT2Only(model_name_or_path=model_name, max_source_length=max_source_length,
                                  max_target_length=max_target_length)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    predictions = []
    current_idx = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            inputs = batch["inputs"]
            gold_intents = batch["targets"]

            if not inputs:
                continue

            predicted_intents = generate_predictions(
                model=model,
                input_texts=inputs,
                decode_mode=eval_decode,
                eval_do_sample=eval_do_sample,
                eval_num_beams=eval_num_beams,
                eval_temperature=eval_temperature,
                eval_top_p=eval_top_p,
            )

            for gold, pred, traj_path in zip(gold_intents, predicted_intents, batch["traj_paths"]):
                current_idx += 1
                predictions.append({
                    "sample_idx": current_idx,
                    "gold": gold.strip(),
                    "pred": pred.strip(),
                    "traj_path": traj_path,
                })

    predictions_path = result_dir / "predictions.json"
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    print(f"Inference complete! {len(predictions)} predictions saved to: {predictions_path}")
    save_run_config(
        str(result_dir), phase="inference", model=model_name, checkpoint_path=str(ckpt_path),
        dataset=dataset_mode, test_original_data_path=test_data_path, test_ocr_data_path=test_ocr_path,
        seed=seed, test_sample=test_sample, max_history_steps=max_history_steps, top_k=top_k,
        ocr_thresh=ocr_thresh, ocr_filter_strategy=ocr_filter_strategy, alpha=alpha,
        compress_history=compress_history, eval_decode=eval_decode, eval_num_beams=eval_num_beams,
        eval_temperature=eval_temperature, eval_top_p=eval_top_p, eval_do_sample=eval_do_sample,
        num_predictions=len(predictions),
        max_source_length=max_source_length, max_target_length=max_target_length,
        remove_debug_overlay=dataset_mode == "memgui3k" and not keep_debug_overlay,
    )

    del model, test_loader, test_dataset
    torch.cuda.empty_cache()
    print("Freed GPU memory")


def train(
    ocr_root,
    epochs,
    note,
    subset_size,
    patience,
    batch_size,
    model_name,
    ocr_thresh,
    max_history_steps,
    top_k,
    compress_history,
    seed,
    dataset_mode="aitz",
    train_sample=-1,
    ocr_filter_strategy="anchor",
    alpha=0.5,
    train_original_data_path=None,
    val_original_data_path=None,
    val_ocr_data_path=None,
    val_sample=-1,
    ckpt_base="./checkpoints",
    max_source_length=1024,
    max_target_length=64,
    keep_debug_overlay=False,
):
    start_time = time.time()

    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Note: {note} (GPT Decoder-only)")
    print(f"Epochs: {epochs}, Batch Size: {batch_size}")
    print(f"Dataset mode: {dataset_mode}")

    train_dataset, val_dataset = build_training_datasets(
        ocr_root=ocr_root,
        ocr_thresh=ocr_thresh,
        max_history_steps=max_history_steps,
        top_k=top_k,
        compress_history=compress_history,
        dataset_mode=dataset_mode,
        ocr_filter_strategy=ocr_filter_strategy,
        alpha=alpha,
        seed=seed, train_sample=train_sample, subset_size=subset_size,
        train_original_data_path=train_original_data_path,
        val_original_data_path=val_original_data_path, val_ocr_data_path=val_ocr_data_path,
        val_sample=val_sample,
        remove_debug_overlay=False if keep_debug_overlay else None,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=text_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=text_collate_fn)

    print(f"Initializing {model_name} model...")
    model = Text2IntentGPT2Only(model_name_or_path=model_name, max_source_length=max_source_length,
                                  max_target_length=max_target_length).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    model_tag = _compact_model_tag(model_name)
    comp_suffix = "_compHist" if compress_history else ""
    note_suffix = f"_{note}" if note else ""
    filter_suffix = f"_f_{ocr_filter_strategy}"
    if ocr_filter_strategy == "weighted":
        filter_suffix += f"_a{alpha}"
    length_suffix = f"_src{max_source_length}_tgt{max_target_length}" if (max_source_length, max_target_length) != (1024, 64) else ""
    save_dir = f"{ckpt_base}/TextGPT_{model_tag}_hist{max_history_steps}_topk{top_k}_ot{ocr_thresh}_bs{batch_size}_ep{epochs}{comp_suffix}{filter_suffix}{note_suffix}{length_suffix}"
    if dataset_mode == "memgui3k" and not keep_debug_overlay:
        save_dir += "_cleanOCR"
    os.makedirs(save_dir, exist_ok=True)
    save_run_config(
        save_dir, phase="train", model=model_name, dataset=dataset_mode, seed=seed,
        train_original_data_path=train_original_data_path,
        val_original_data_path=val_original_data_path, ocr_root=ocr_root,
        val_ocr_data_path=val_ocr_data_path, train_sample=train_sample, val_sample=val_sample,
        train_episodes=len(train_dataset), val_episodes=len(val_dataset),
        max_history_steps=max_history_steps, top_k=top_k, ocr_thresh=ocr_thresh,
        ocr_filter_strategy=ocr_filter_strategy, alpha=alpha, compress_history=compress_history,
        epochs=epochs, batch_size=batch_size,
        max_source_length=max_source_length, max_target_length=max_target_length,
        remove_debug_overlay=dataset_mode == "memgui3k" and not keep_debug_overlay,
    )

    log_file = os.path.join(save_dir, "training_loss.csv")
    with open(log_file, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train_Loss", "Val_Loss", "Learning_Rate"])

    best_val_loss = float("inf")
    history_train_loss = []
    history_val_loss = []
    epochs_no_improve = 0

    print("\nStarting GPT decoder-only fine-tuning...")
    for epoch in tqdm(range(epochs), desc=f"Overall Progress [{note}]", position=0):
        model.train()
        total_train_loss = 0.0

        train_bar = tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}", position=1, leave=False)
        for batch in train_bar:
            inputs = batch["inputs"]
            targets = batch["targets"]
            if not inputs:
                continue

            optimizer.zero_grad()
            loss = model(input_texts=inputs, target_texts=targets)
            loss.backward()
            optimizer.step()

            loss_item = float(loss.item())
            total_train_loss += loss_item
            train_bar.set_postfix({"loss": f"{loss_item:.4f}"})

        avg_train_loss = total_train_loss / max(1, len(train_loader))

        model.eval()
        total_val_loss = 0.0
        val_bar = tqdm(val_loader, desc=f"Valid Epoch {epoch+1}/{epochs}", position=1, leave=False)
        sample_printed = False

        with torch.no_grad():
            for batch in val_bar:
                inputs = batch["inputs"]
                targets = batch["targets"]
                if not inputs:
                    continue

                loss = model(input_texts=inputs, target_texts=targets)
                total_val_loss += float(loss.item())

                if not sample_printed:
                    generated_texts = model(input_texts=inputs)
                    tqdm.write("\n" + "=" * 50)
                    tqdm.write(f"Text-GPT | Epoch {epoch+1} spot check:")
                    for idx in range(min(2, len(generated_texts))):
                        tqdm.write(f"[Gold]: {targets[idx]}")
                        tqdm.write(f"[Pred]: {generated_texts[idx]}")
                    tqdm.write("=" * 50 + "\n")
                    sample_printed = True

        avg_val_loss = total_val_loss / max(1, len(val_loader))
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        tqdm.write(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr}")

        with open(log_file, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, avg_train_loss, avg_val_loss, current_lr])

        history_train_loss.append(avg_train_loss)
        history_val_loss.append(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_ckpt_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), best_ckpt_path)
            tqdm.write(f"New best Val Loss ({best_val_loss:.4f}), saved!")
        else:
            epochs_no_improve += 1
            tqdm.write(f"Val Loss not improved ({epochs_no_improve} consecutive)")

        if epochs_no_improve >= patience:
            tqdm.write(f"Early stopping after {patience} epochs without improvement!")
            break

    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(history_train_loss) + 1), history_train_loss, marker=".", color="b", label="Train Loss")
    plt.plot(range(1, len(history_val_loss) + 1), history_val_loss, marker=".", color="r", label="Val Loss")
    plt.title(f"Text-GPT Fine-tuning ({note})", fontsize=16)
    plt.xlabel("Epoch", fontsize=14)
    plt.ylabel("Loss", fontsize=14)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.legend(fontsize=12)

    plot_path = os.path.join(save_dir, "loss_curve.png")
    plt.savefig(plot_path, bbox_inches="tight", dpi=300)
    print(f"\nTraining complete! Plot saved to: {plot_path}")

    _ = time.time() - start_time
    return save_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Text-GPT GUI Intent Prediction (Decoder-only)")
    parser.add_argument("--ocr_root", type=str, default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/train")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--note", type=str, default="try2")
    parser.add_argument("--subset", type=int, default=-1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--model", type=str, default="/data/zhanyirui/LLM/gpt2")
    parser.add_argument("--ocr_thresh", type=float, default=0.8)
    parser.add_argument("--max_history_steps", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--compress_history", action="store_true", help="Remove SCROLL steps from history")
    parser.add_argument("--seed", type=int, default=42)
    # inference params
    parser.add_argument("--skip_inference", action="store_true", help="Skip post-training inference")
    parser.add_argument("--only_inference", action="store_true", help="Inference only, skip training")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Checkpoint dir or .pth file for --only_inference")
    parser.add_argument("--test_original_data_path", type=str, default="/data/zhanyirui/gui/android_in_the_zoo/test")
    parser.add_argument("--test_ocr_data_path", type=str, default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test")
    parser.add_argument("--eval_decode", type=str, default="beam", choices=["beam", "greedy", "sample"])
    parser.add_argument("--eval_do_sample", type=int, default=1, choices=[0, 1])
    parser.add_argument("--eval_num_beams", type=int, default=4)
    parser.add_argument("--eval_temperature", type=float, default=0.7)
    parser.add_argument("--eval_top_p", type=float, default=0.9)
    parser.add_argument("--dataset", type=str, default="aitz", choices=["aitz", "android_control", "androidworld", "memgui3k"])
    parser.add_argument("--train_sample", type=int, default=-1)
    parser.add_argument("--test_sample", type=int, default=-1)
    parser.add_argument("--ocr_filter_strategy", type=str, default="anchor",
                        choices=["anchor", "random", "top_down", "weighted", "none"],
                        help="OCR element filter strategy")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight for weighted strategy: alpha*top_k from top_down, (1-alpha)*top_k from anchor")

    parser.add_argument("--ckpt_base", default="./checkpoints", help="Base directory for trained checkpoints")
    add_data_arguments(parser)
    args = parser.parse_args()
    configure_androidworld_defaults(args, parser)

    if args.only_inference:
        if args.checkpoint_path is None:
            print("--only_inference requires --checkpoint_path")
            exit(1)

        ckpt_path = args.checkpoint_path
        if os.path.isfile(ckpt_path):
            save_dir = os.path.dirname(ckpt_path)
        elif os.path.isdir(ckpt_path):
            save_dir = ckpt_path
        else:
            print(f"checkpoint_path does not exist: {args.checkpoint_path}")
            exit(1)

        inference(
            save_dir=save_dir,
            model_name=args.model,
            test_data_path=args.test_original_data_path,
            test_ocr_path=args.test_ocr_data_path,
            ocr_thresh=args.ocr_thresh,
            max_history_steps=args.max_history_steps,
            top_k=args.top_k,
            compress_history=args.compress_history,
            batch_size=args.batch_size,
            eval_decode=args.eval_decode,
            eval_num_beams=args.eval_num_beams,
            eval_temperature=args.eval_temperature,
            eval_top_p=args.eval_top_p,
            eval_do_sample=bool(args.eval_do_sample),
            dataset_mode=args.dataset,
            test_sample=args.test_sample,
            ocr_filter_strategy=args.ocr_filter_strategy,
            alpha=args.alpha,
            checkpoint_path=args.checkpoint_path,
            output_dir=args.output_dir,
            seed=args.seed,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            keep_debug_overlay=args.keep_debug_overlay,
        )
    else:
        save_dir = train(
            ocr_root=args.ocr_root,
            epochs=args.epochs,
            note=args.note,
            subset_size=args.subset,
            patience=args.patience,
            batch_size=args.batch_size,
            model_name=args.model,
            ocr_thresh=args.ocr_thresh,
            max_history_steps=args.max_history_steps,
            top_k=args.top_k,
            compress_history=args.compress_history,
            seed=args.seed,
            dataset_mode=args.dataset,
            train_sample=args.train_sample,
            ocr_filter_strategy=args.ocr_filter_strategy,
            alpha=args.alpha,
            train_original_data_path=args.train_original_data_path,
            val_original_data_path=args.val_original_data_path,
            val_ocr_data_path=args.val_ocr_data_path,
            val_sample=args.val_sample,
            ckpt_base=args.ckpt_base,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            keep_debug_overlay=args.keep_debug_overlay,
        )

        if not args.skip_inference:
            inference(
                save_dir=save_dir,
                model_name=args.model,
                test_data_path=args.test_original_data_path,
                test_ocr_path=args.test_ocr_data_path,
                ocr_thresh=args.ocr_thresh,
                max_history_steps=args.max_history_steps,
                top_k=args.top_k,
                compress_history=args.compress_history,
                batch_size=args.batch_size,
                eval_decode=args.eval_decode,
                eval_num_beams=args.eval_num_beams,
                eval_temperature=args.eval_temperature,
                eval_top_p=args.eval_top_p,
                eval_do_sample=bool(args.eval_do_sample),
                dataset_mode=args.dataset,
                test_sample=args.test_sample,
                ocr_filter_strategy=args.ocr_filter_strategy,
                alpha=args.alpha,
                output_dir=args.output_dir,
                seed=args.seed,
                max_source_length=args.max_source_length,
                max_target_length=args.max_target_length,
                keep_debug_overlay=args.keep_debug_overlay,
            )
