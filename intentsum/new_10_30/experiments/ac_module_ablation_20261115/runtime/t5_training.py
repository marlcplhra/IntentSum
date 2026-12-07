"""Tokenize training examples once; retain the existing tokenizer and padding."""
import os
import random
import tempfile
import time

import torch
from torch.utils.data import Dataset
from source_tokenization import tokenize_sources


class TokenizedDataset(Dataset):
    """Cache unpadded IDs in RAM instead of repeating CPU tokenization each epoch."""

    def __init__(self, dataset, tokenizer, max_source_length, max_target_length, chunk_size=256,
                 allow_source_truncation=True):
        started = time.perf_counter()
        self.rows = []
        for start in range(0, len(dataset), chunk_size):
            rows = [dataset[i] for i in range(start, min(start + chunk_size, len(dataset)))]
            sources = tokenize_sources(
                tokenizer, [row['input_prompt'] for row in rows], max_source_length,
                padding=False, return_attention_mask=False,
                allow_source_truncation=allow_source_truncation,
            )['input_ids']
            targets = tokenizer(
                [row['target_intent'] for row in rows], padding=False, truncation=True,
                max_length=max_target_length, return_attention_mask=False,
            )['input_ids']
            for row, source, target in zip(rows, sources, targets):
                self.rows.append(dict(input_ids=source, labels=target,
                                      input_prompt=row['input_prompt'], target_intent=row['target_intent'],
                                      traj_path=row['traj_path']))
        self.elapsed_seconds = time.perf_counter() - started

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class TokenBatchCollator:
    """Dynamic padding with the same IDs, masks and ignored labels as before."""

    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id
        self.padding_side = tokenizer.padding_side

    def __call__(self, rows):
        source_length = max(len(row['input_ids']) for row in rows)
        target_length = max(len(row['labels']) for row in rows)
        inputs = torch.full((len(rows), source_length), self.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(inputs)
        labels = torch.full((len(rows), target_length), -100, dtype=torch.long)
        for i, row in enumerate(rows):
            source, target = row['input_ids'], row['labels']
            src = slice(source_length-len(source), source_length) if self.padding_side == 'left' else slice(0, len(source))
            tgt = slice(target_length-len(target), target_length) if self.padding_side == 'left' else slice(0, len(target))
            inputs[i, src] = torch.tensor(source)
            attention[i, src] = 1
            target_ids = torch.tensor(target)
            labels[i, tgt] = target_ids.masked_fill(target_ids == self.pad_token_id, -100)
        batch = dict(input_ids=inputs, attention_mask=attention, labels=labels,
                    inputs=[row['input_prompt'] for row in rows],
                    targets=[row['target_intent'] for row in rows],
                    traj_paths=[row['traj_path'] for row in rows])
        if all('augmentation' in row for row in rows):
            batch['augmentations'] = [row['augmentation'] for row in rows]
        return batch


def validate_precision(precision, device):
    if precision not in {'fp32', 'bf16'}:
        raise ValueError('precision must be fp32 or bf16')
    if precision == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('bf16 training requires a CUDA GPU with bfloat16 support')


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def atomic_torch_save(value, path):
    """Replace a checkpoint only after its new contents have been written."""
    descriptor, temporary = tempfile.mkstemp(prefix='.checkpoint-', suffix='.tmp',
                                              dir=os.path.dirname(os.path.abspath(path)))
    os.close(descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def capture_rng_state():
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng_state(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
