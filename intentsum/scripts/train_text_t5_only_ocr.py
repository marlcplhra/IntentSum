from ablation_modes import ABLATION_MODES, context_module, cache_builder
import os

import csv
import json
import math
import random
import time
import argparse
from contextlib import nullcontext
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, DistributedSampler
from torch.nn.parallel import DistributedDataParallel
import distributed_training as distributed
from transformers import T5ForConditionalGeneration, T5Tokenizer
from tqdm import tqdm

# ==========================================
# 1. 导入纯文本 Dataset
# ==========================================
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset, text_collate_fn
from training_data import (
    add_data_arguments, build_training_datasets, configure_androidworld_defaults,
    guard_inference_destination, inference_paths, save_run_config,
)
from intent_schema_v3 import SCHEMA_VERSION as V3_TARGET_SCHEMA, parse_structured_prediction
from t5_training import (
    TokenizedDataset, TokenBatchCollator, validate_precision, synchronize,
    atomic_torch_save, capture_rng_state, restore_rng_state,
)
from prompt_length_stats import (
    collect_prompt_length_stats, print_prompt_length_stats,
    save_prompt_length_stats, load_prompt_length_stats,
)
from source_tokenization import configure_tokenizer, tokenize_sources, validate_source_limit
from training_timing import TrainingTimer, utc_now
from inference_compatibility import validate_inference_config


EVIDENCE_MODES = {'evidence', 'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'concat'}


def context_version(context_mode):
    if context_mode in ABLATION_MODES:
        return context_mode
    return {
        'evidence': 'evidence_v1_ocr960_space_nokbd', 'evidence_v2': 'evidence_v2',
        'evidence_v3': 'evidence_v3', 'action_delta': 'action_delta_v1', 'action_delta_v2': 'action_delta_v2',
        'action_delta_v3': 'action_delta_v3', 'action_delta_v4': 'action_delta_v4',
        'action_delta_v4_grid2_final': 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type': 'action_delta_v3_grid2_type', 'action_delta_v5': 'action_delta_v5',
        'concat': 'concat_v1',
    }.get(context_mode, 'legacy')


def context_options(context_mode, max_source_length=None):
    if context_mode in ABLATION_MODES:
        return dict(context_module(context_mode).configuration(), source_length_limit=max_source_length)
    if context_mode == 'action_delta_v3_grid2_type':
        from action_delta_v3_grid2_type_context import configuration
        return dict(configuration(), source_length_limit=max_source_length)
    if context_mode == 'action_delta_v4_grid2_final':
        from action_delta_v4_grid2_final_context import configuration
        return dict(configuration(), source_length_limit=max_source_length)
    if context_mode == 'action_delta_v5':
        from action_delta_v5_context import configuration
        return dict(configuration(), source_length_limit=max_source_length)
    if context_mode == 'action_delta_v4':
        from action_delta_v4_context import configuration
        return dict(configuration(), source_length_limit=max_source_length)
    if context_mode == 'action_delta_v3':
        from action_delta_v3_context import configuration
        return dict(configuration(), source_length_limit=max_source_length)
    if context_mode == 'action_delta_v2':
        from action_delta_v2_context import configuration
        # Prompt caches retain full text; this configuration describes model input.
        return dict(configuration(), source_length_limit=max_source_length,
                    truncation_policy='left')
    if context_mode == 'concat':
        from concat_context import configuration
        return configuration()
    if context_mode == 'action_delta':
        from action_delta_context import configuration
        return configuration()
    return None


def removes_debug_overlay(context_mode, dataset_mode, keep_debug_overlay):
    if context_mode == 'concat':
        return False
    if keep_debug_overlay:
        return False
    return context_mode in {'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'} or dataset_mode == 'memgui3k'


def source_policy_description(context_mode):
    return ('preserve complete instruction prefix and newlines; truncate trajectory from left'
            if context_mode in {'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'} else 'truncate left')


def resolve_no_repeat_ngram_size(value, context_mode):
    if value is None:
        return 0 if context_mode in {'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'evidence_v3'} else 2
    if not isinstance(value, int) or value < 0:
        raise ValueError('no_repeat_ngram_size must be a non-negative integer; 0 disables it')
    return value

# ==========================================
# 2. 纯文本大模型封装类
# ==========================================
class Text2IntentModel(nn.Module):
    def __init__(self, model_name="t5-base", max_source_length=1024, max_target_length=64,
                 gradient_checkpointing=False, no_repeat_ngram_size=None, allow_source_truncation=True,
                 context_mode='legacy', tokenizer_name=None):
    # def __init__(self, model_name="t5-small", max_source_length=512, max_target_length=64):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = T5Tokenizer.from_pretrained(tokenizer_name or model_name)

        configure_tokenizer(self.tokenizer, context_mode)
        if allow_source_truncation:
            validate_source_limit(self.tokenizer, max_source_length)

        self.seq2seq = T5ForConditionalGeneration.from_pretrained(model_name)
        if context_mode in {'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'}:
            if len(self.tokenizer) > self.seq2seq.get_input_embeddings().num_embeddings:
                self.seq2seq.resize_token_embeddings(len(self.tokenizer))
            # T5-base already has unused padded vocabulary rows. Do not shrink it.
            newline_id = self.tokenizer.convert_tokens_to_ids('\n')
            space_id = self.tokenizer.convert_tokens_to_ids('▁')
            with torch.no_grad():
                self.seq2seq.get_input_embeddings().weight[newline_id].copy_(
                    self.seq2seq.get_input_embeddings().weight[space_id])
        if gradient_checkpointing:
            # Recompute transformer activations during backward instead of retaining
            # every 4096-token attention map. This does not alter the model inputs or
            # training objective and is shared by all evidence_v2 benchmarks.
            self.seq2seq.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
            self.seq2seq.config.use_cache = False

        self.max_source_length = max_source_length if allow_source_truncation else None
        self.max_target_length = max_target_length
        self.no_repeat_ngram_size = resolve_no_repeat_ngram_size(no_repeat_ngram_size, context_mode)
        self.allow_source_truncation = allow_source_truncation

    def forward(self, input_texts=None, target_texts=None, encoded_batch=None):
        """
        前向传播计算 Loss，或生成文本
        """
        # Encoded training batches have already been truncated during tokenization.
        if encoded_batch is not None:
            inputs = {key: encoded_batch[key].to(self.device, non_blocking=True)
                      for key in ('input_ids', 'attention_mask')}
            labels = encoded_batch.get('labels')
            if labels is not None:
                labels = labels.to(self.device, non_blocking=True)
                return self.seq2seq(**inputs, labels=labels, use_cache=False).loss
            return self._generate(inputs)
        inputs = tokenize_sources(
            self.tokenizer, input_texts, self.max_source_length,
            padding=True,
            allow_source_truncation=getattr(self, 'allow_source_truncation', True),
            return_tensors="pt"
        ).to(self.device)

        if target_texts is not None:
            # 训练模式：计算 Loss
            labels = self.tokenizer(
                target_texts,
                padding=True,
                truncation=True,
                max_length=self.max_target_length,
                return_tensors="pt"
            ).input_ids.to(self.device)

            # 将 padding_token 替换为 -100，告诉 T5 在计算 Loss 时忽略这些位置
            labels[labels == self.tokenizer.pad_token_id] = -100

            outputs = self.seq2seq(**inputs, labels=labels, use_cache=False)
            return outputs.loss

        else:
            # 推理模式：生成意图
            return self._generate(inputs)

    def _generate(self, inputs):
        generated_ids = self.seq2seq.generate(
            inputs['input_ids'], attention_mask=inputs['attention_mask'],
            max_length=self.max_target_length, num_beams=4,
            early_stopping=True, length_penalty=1.0, use_cache=True,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
        )
        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


def generate_predictions(model, input_texts, decode_mode, eval_do_sample, eval_num_beams, eval_temperature, eval_top_p):
    """
    与 evaluate 脚本的解码协议对齐：
    - beam: beam search
    - greedy: greedy decoding
    - sample: nucleus sampling
    """
    inputs = tokenize_sources(
        model.tokenizer, input_texts, model.max_source_length,
        padding=True,
        allow_source_truncation=getattr(model, 'allow_source_truncation', True),
        return_tensors="pt",
    ).to(model.device)

    if decode_mode == "beam":
        generated_ids = model.seq2seq.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_length=model.max_target_length,
            num_beams=eval_num_beams,
            early_stopping=True,
            length_penalty=1.0,
            use_cache=True,
            no_repeat_ngram_size=model.no_repeat_ngram_size,
        )
    elif decode_mode == "greedy":
        generated_ids = model.seq2seq.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_length=model.max_target_length,
            num_beams=1,
            do_sample=False,
            use_cache=True,
            no_repeat_ngram_size=model.no_repeat_ngram_size,
        )
    elif decode_mode == "sample":
        generated_ids = model.seq2seq.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_length=model.max_target_length,
            do_sample=eval_do_sample,
            temperature=eval_temperature,
            top_p=eval_top_p,
            use_cache=True,
            no_repeat_ngram_size=model.no_repeat_ngram_size,
        )
    else:
        raise ValueError(f"未知 eval_decode: {decode_mode}")

    return model.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


def inference(save_dir, model_name, test_data_path, test_ocr_path, ocr_thresh,
              max_history_steps, top_k, compress_history, batch_size,
              eval_decode, eval_num_beams, eval_temperature, eval_top_p, eval_do_sample,
              dataset_mode="aitz", test_sample=-1, ocr_filter_strategy="anchor", alpha=0.5,
              ablation_no_order_no_action=False, checkpoint_path=None, output_dir=None, seed=42,
              max_source_length=1024, max_target_length=64, keep_debug_overlay=False,
              context_mode="legacy", allow_context_implementation_mismatch=False,
              no_repeat_ngram_size=None):
    """训练完成后，加载最佳模型进行推理，保存预测结果到 predictions.json"""
    if max_source_length is None or max_source_length <= 0:
        raise ValueError('max_source_length must be a positive integer')
    no_repeat_ngram_size = resolve_no_repeat_ngram_size(no_repeat_ngram_size, context_mode)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path, result_dir = inference_paths(save_dir, checkpoint_path, output_dir, dataset_mode)
    training_config_path = ckpt_path.parent / "training_config.json"
    inference_context_options = context_options(context_mode, max_source_length)
    compatibility = {}
    if training_config_path.is_file():
        training_config = json.loads(training_config_path.read_text(encoding="utf-8"))
        expected = {
            "dataset": dataset_mode,
            "max_source_length": max_source_length,
            "max_target_length": max_target_length,
            "ocr_thresh": ocr_thresh,
            "context_mode": context_mode,
            "context_version": context_version(context_mode),
            "context_options": inference_context_options,
            "remove_debug_overlay": removes_debug_overlay(
                context_mode, dataset_mode, keep_debug_overlay,
            ),
        }
        compatibility = validate_inference_config(
            training_config, expected, training_config_path,
            allow_context_implementation_mismatch=allow_context_implementation_mismatch,
        )
    guard_inference_destination(
        result_dir,
        checkpoint_path=str(ckpt_path.resolve()), dataset=dataset_mode, seed=seed,
        max_source_length=max_source_length, max_target_length=max_target_length,
        ocr_thresh=ocr_thresh,
        context_mode=context_mode,
        context_version=context_version(context_mode),
        context_options=inference_context_options,
        remove_debug_overlay=removes_debug_overlay(context_mode, dataset_mode, keep_debug_overlay),
        no_repeat_ngram_size=no_repeat_ngram_size,
        eval_decode=eval_decode, eval_num_beams=eval_num_beams,
        eval_temperature=eval_temperature, eval_top_p=eval_top_p, eval_do_sample=eval_do_sample,
    )
    random.seed(seed)
    torch.manual_seed(seed)

    print(f"\n🚀 开始推理阶段...")
    print(f"📂 测试集原数据: {test_data_path}")
    print(f"📂 测试集OCR数据: {test_ocr_path}")
    print(f'Model source input: at most {max_source_length} tokens; {source_policy_description(context_mode)}')

    context_tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(
        model_name, local_files_only=True,
    ), context_mode) if context_mode in EVIDENCE_MODES else None
    if context_tokenizer is not None:
        validate_source_limit(context_tokenizer, max_source_length)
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
        ablation_no_order_no_action=ablation_no_order_no_action,
        remove_debug_overlay=False if keep_debug_overlay else None,
        context_mode=context_mode, context_token_budget=max_source_length,
        context_tokenizer=context_tokenizer,
    )

    # 随机子采样（用于 Android-Control 等大数据集，保证与 run.py baseline 一致）
    if test_sample > 0 and test_sample < len(test_dataset):
        random.seed(seed)
        sampled_indices = random.sample(range(len(test_dataset)), test_sample)
        sampled_indices.sort()
        test_dataset = Subset(test_dataset, sampled_indices)
        print(f"🎲 测试集随机采样 {test_sample} 条数据 (seed={seed})")

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=text_collate_fn)
    print(f"📦 测试集样本数: {len(test_dataset)}")

    model = Text2IntentModel(
        model_name=model_name, max_source_length=max_source_length,
        max_target_length=max_target_length,
        no_repeat_ngram_size=no_repeat_ngram_size,
        allow_source_truncation=True, context_mode=context_mode,
    )
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    prompt_stats = load_prompt_length_stats(ckpt_path.parent)
    prompt_stats['test'] = collect_prompt_length_stats(test_dataset, model.tokenizer, max_source_length)
    print_prompt_length_stats('test', prompt_stats['test'])
    save_prompt_length_stats(result_dir, prompt_stats)

    predictions = []
    current_idx = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Model Inference"):
            inputs = batch["inputs"]
            gold_intents = batch.get("gold_targets", batch["targets"])

            if not inputs:
                continue

            generated_targets = generate_predictions(
                model=model,
                input_texts=inputs,
                decode_mode=eval_decode,
                eval_do_sample=eval_do_sample,
                eval_num_beams=eval_num_beams,
                eval_temperature=eval_temperature,
                eval_top_p=eval_top_p,
            )

            compressions = batch.get("context_compressions", [None] * len(gold_intents))
            for gold, generated, traj_path, compression in zip(
                gold_intents, generated_targets, batch["traj_paths"], compressions,
            ):
                if context_mode == 'evidence_v3':
                    pred, predicted_facts = parse_structured_prediction(generated)
                else:
                    pred, predicted_facts = generated, None
                current_idx += 1
                predictions.append({
                    "sample_idx": current_idx,
                    "gold": gold.strip(),
                    "pred": pred.strip(),
                    "traj_path": traj_path,
                })
                if context_mode in EVIDENCE_MODES:
                    predictions[-1]['context_compression'] = compression
                if context_mode == 'evidence_v3':
                    predictions[-1]['raw_structured_pred'] = generated.strip()
                    predictions[-1]['predicted_facts'] = predicted_facts
                    predictions[-1]['target_schema'] = V3_TARGET_SCHEMA

    predictions_path = result_dir / "predictions.json"
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    print(f"✅ 推理完成！共 {len(predictions)} 条预测，保存至: {predictions_path}")
    save_run_config(
        str(result_dir), phase="inference", model=model_name, checkpoint_path=str(ckpt_path),
        dataset=dataset_mode, test_original_data_path=test_data_path, test_ocr_data_path=test_ocr_path,
        seed=seed, test_sample=test_sample, max_history_steps=max_history_steps, top_k=top_k,
        ocr_thresh=ocr_thresh, ocr_filter_strategy=ocr_filter_strategy, alpha=alpha,
        compress_history=compress_history, ablation_no_order_no_action=ablation_no_order_no_action,
        eval_decode=eval_decode, eval_num_beams=eval_num_beams, eval_temperature=eval_temperature,
        eval_top_p=eval_top_p, eval_do_sample=eval_do_sample, num_predictions=len(predictions),
        batch_size=batch_size,
        max_source_length=max_source_length, max_target_length=max_target_length,
        remove_debug_overlay=removes_debug_overlay(context_mode, dataset_mode, keep_debug_overlay),
        context_mode=context_mode, context_version=context_version(context_mode),
        context_options=inference_context_options,
        target_schema=V3_TARGET_SCHEMA if context_mode == 'evidence_v3' else 'free_text',
        no_repeat_ngram_size=no_repeat_ngram_size,
        **compatibility,
    )

    del model, test_loader, test_dataset
    torch.cuda.empty_cache()
    print("🗑️ 已释放模型与数据集的 GPU 显存")


# ==========================================
# 3. 训练主循环
# ==========================================
def accumulation_window_size(batch_index, num_batches, accumulation_steps):
    """Return the divisor for this microbatch, including a short final window."""
    window_start = (batch_index // accumulation_steps) * accumulation_steps
    return min(accumulation_steps, num_batches - window_start)


def is_optimizer_step(batch_index, num_batches, accumulation_steps):
    """Step after each complete window and after the final partial window."""
    return (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == num_batches


def evaluate_validation(model, val_loader, device, precision, epoch, global_step, show_samples):
    """Mean NLL over all nonignored target tokens, including EOS, excluding padding."""
    was_training = model.training
    model.eval()
    started = time.perf_counter()
    total_nll = torch.zeros((), device=device, dtype=torch.float64)
    total_tokens = 0
    sample_printed = False
    try:
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Valid Epoch {epoch+1}, Step {global_step}",
                              position=2, leave=False, disable=not distributed.primary()):
                if not batch['inputs']:
                    continue
                token_count = int(batch['labels'].ne(-100).sum().item())
                if not token_count:
                    continue
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=precision == 'bf16'):
                    loss = model(encoded_batch=batch)
                total_nll += loss.detach().double() * token_count
                total_tokens += token_count
                if show_samples and not sample_printed and distributed.primary():
                    generated = model(input_texts=batch['inputs'][:2])
                    tqdm.write(f"\nText-T5 validation samples | Epoch {epoch+1}, Step {global_step}")
                    for target, prediction in zip(batch['targets'][:2], generated):
                        tqdm.write(f"Target: {target}\nPrediction: {prediction}")
                    sample_printed = True
        totals = distributed.sum_tensor(torch.stack((total_nll, total_nll.new_tensor(total_tokens))))
        total_nll, total_tokens = totals[0], totals[1].item()
        if not total_tokens:
            raise ValueError('Validation dataset contains no valid target tokens')
        average = total_nll.item() / total_tokens
        if not math.isfinite(average):
            raise ValueError(f'Non-finite validation loss at step {global_step}: {average}')
        synchronize(device)
        return average, time.perf_counter() - started
    finally:
        model.train(was_training)


def write_loss_history(save_dir, epoch_history, validation_history):
    """Rewrite the small CSV histories from the last committed checkpoint state."""
    columns = {
        'training_loss.csv': (['Epoch', 'Train_Loss', 'Val_Loss', 'Learning_Rate',
                              'Train_Seconds', 'Val_Seconds', 'Save_Seconds',
                              'Train_Examples_Per_Second', 'Global_Step'], epoch_history),
        'validation_loss.csv': (['Global_Step', 'Epoch', 'Microbatch', 'Train_Loss',
                                'Val_Loss', 'Learning_Rate', 'Val_Seconds', 'Save_Seconds',
                                'Is_Best', 'Is_Epoch_End', 'LR_Reduced',
                                'LR_Bad_Validations', 'Early_Stop_Bad_Validations',
                                'Early_Stopped', 'Train_Interval_Seconds', 'Train_Epoch_Seconds',
                                'Elapsed_Wall_Seconds', 'Validated_At_UTC'], validation_history),
    }
    for filename, (header, rows) in columns.items():
        with open(os.path.join(save_dir, filename), 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)


def train(ocr_root, epochs, note, subset_size, patience, batch_size, model_name, ocr_thresh, max_history_steps, top_k, compress_history, seed, dataset_mode="aitz", train_sample=-1, ocr_filter_strategy="anchor", alpha=0.5, ablation_no_order_no_action=False, ckpt_base="./checkpoints", train_original_data_path=None, val_original_data_path=None, val_ocr_data_path=None, val_sample=-1, max_source_length=1024, max_target_length=64, keep_debug_overlay=False, context_mode="legacy", gradient_accumulation_steps=1, max_grad_norm=1.0, gradient_checkpointing=False, precision='fp32', log_every=20, eval_steps=None, resume_from_checkpoint=None, output_dir=None, lr_patience=5, test_data_path=None, test_ocr_path=None, test_loss_every=500):
    timer = TrainingTimer()
    start_time = time.perf_counter()
    v5 = context_mode == 'action_delta_v5'
    if v5 and (dataset_mode != 'android_control' or test_loss_every <= 0):
        raise ValueError('v5 training requires android_control and a positive test_loss_every')
    if max_source_length is None or max_source_length <= 0:
        raise ValueError('max_source_length must be a positive integer')

    if batch_size <= 0 or gradient_accumulation_steps <= 0:
        raise ValueError('batch_size and gradient_accumulation_steps must be positive')
    if max_grad_norm < 0:
        raise ValueError('max_grad_norm must be non-negative')
    if epochs <= 0 or patience <= 0:
        raise ValueError('epochs and early-stopping patience must be positive')
    if eval_steps is None:
        eval_steps = 200 if context_mode in {'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'concat'} else 0
    if eval_steps < 0:
        raise ValueError('eval_steps must be non-negative; 0 means epoch end only')

    if lr_patience <= 0:
        raise ValueError('lr_patience must be a positive validation check count')

    device = distributed.initialize()
    torch.manual_seed(seed)
    validate_precision(precision, device)
    if log_every <= 0:
        raise ValueError('log_every must be positive')
    print(f"🖥️ 使用设备: {device}")
    print(f"📝 实验备注: {note} (纯文本大模型直出方案)")
    effective_batch_size = batch_size * gradient_accumulation_steps * distributed.world_size()
    print(f"🔄 计划总轮数: {epochs}, Micro Batch Size: {batch_size}, "
          f"Gradient Accumulation: {gradient_accumulation_steps}, "
          f"Effective Batch Size: {effective_batch_size}")
    print(f"DDP world size: {distributed.world_size()}; rank: {distributed.rank()}; batch size is per GPU")
    print(f"💾 Gradient Checkpointing: {gradient_checkpointing}")
    print(f"Training precision: {precision}; tokenize once; log every {log_every} microbatches")
    print(f"Validation/save: every {eval_steps} optimizer steps plus epoch end" if eval_steps else
          'Validation/save: epoch end only')
    print(f'LR decay: halve after {lr_patience} consecutive validation checks without a new best')
    print(f'Early stopping: {patience} consecutive validation checks without a new best')
    print(f"📦 数据集模式: {dataset_mode}")
    print(f'Model source input: at most {max_source_length} tokens; {source_policy_description(context_mode)}')

    context_tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(
        model_name, local_files_only=True,
    ), context_mode) if context_mode in EVIDENCE_MODES else None
    if context_tokenizer is not None:
        validate_source_limit(context_tokenizer, max_source_length)
    with distributed.primary_first():
        train_dataset, val_dataset = build_training_datasets(
            ocr_root=ocr_root, ocr_thresh=ocr_thresh,
            max_history_steps=max_history_steps, top_k=top_k, compress_history=compress_history,
            dataset_mode=dataset_mode, ocr_filter_strategy=ocr_filter_strategy, alpha=alpha,
            ablation_no_order_no_action=ablation_no_order_no_action,
            seed=seed, sampling_seed=seed,
            train_sample=train_sample, subset_size=subset_size,
            train_original_data_path=train_original_data_path,
            val_original_data_path=val_original_data_path, val_ocr_data_path=val_ocr_data_path,
            val_sample=val_sample,
            remove_debug_overlay=False if keep_debug_overlay else None,
            context_mode=context_mode, context_token_budget=max_source_length,
            context_tokenizer=context_tokenizer,
        )

    # 初始化模型 (纯文本方案不再需要 SBERT)
    timer.switch('model_initialization')
    print(f"📦 正在初始化 {model_name} 模型...")
    no_repeat_ngram_size = 0 if context_mode in {'evidence_v3', 'action_delta_v5', 'action_delta_v4_grid2_final'} else 2
    model = Text2IntentModel(
        model_name=model_name, max_source_length=max_source_length,
        max_target_length=max_target_length,
        gradient_checkpointing=gradient_checkpointing,
        no_repeat_ngram_size=no_repeat_ngram_size,
        allow_source_truncation=True, context_mode=context_mode,
    ).to(device)
    model.device = device
    synchronize(device)
    timer.switch('prompt_statistics')

    prompt_stats = {
        'train': collect_prompt_length_stats(train_dataset, model.tokenizer, max_source_length),
        'validation': collect_prompt_length_stats(val_dataset, model.tokenizer, max_source_length),
    }
    for split, stats in prompt_stats.items():
        print_prompt_length_stats(split, stats)

    preprocessing_seconds = time.perf_counter() - start_time
    timer.switch('tokenization')
    raw_train_dataset = train_dataset if v5 else None
    train_dataset = TokenizedDataset(train_dataset, model.tokenizer, max_source_length, max_target_length)
    val_dataset = TokenizedDataset(val_dataset, model.tokenizer, max_source_length, max_target_length)
    tokenization_seconds = train_dataset.elapsed_seconds + val_dataset.elapsed_seconds
    print(f'One-time tokenization: {tokenization_seconds:.1f}s; '
          f'train={len(train_dataset)}, validation={len(val_dataset)}')
    train_clean = train_dataset
    augmentation_counts = Counter()
    monitor = None
    if v5:
        from ocr_augmentation_v5 import AugmentedDataset, count_batch
        train_dataset = AugmentedDataset(train_clean, raw_train_dataset, model.tokenizer,
                                         max_source_length, seed=seed)
        del raw_train_dataset
        print('v5 augmentation: ' + json.dumps(train_dataset.summary, ensure_ascii=False), flush=True)
    timer.switch('setup')
    collator = TokenBatchCollator(model.tokenizer)
    # A separate epoch seed reproduces the shuffled order when resuming mid-epoch,
    # without advancing the global RNG used by dropout.
    train_generator = torch.Generator()
    train_sampler = (DistributedSampler(train_dataset, seed=seed, shuffle=True, drop_last=False)
                     if distributed.active() else None)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=train_sampler is None,
                              sampler=train_sampler,
                              collate_fn=collator, pin_memory=device.type == 'cuda',
                              generator=train_generator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            sampler=distributed.EvaluationSampler(val_dataset),
                            collate_fn=collator, pin_memory=device.type == 'cuda',
                            generator=torch.Generator().manual_seed(seed))
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError('Training and validation datasets must both be non-empty')

    # 纯语言模型微调，学习率可以稍微大一点
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    # PyTorch reduces when bad checks > patience, so N consecutive misses uses N-1.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=lr_patience - 1,
        threshold=0.0, threshold_mode='abs')

    note_suffix = f"_{note}" if note else ""
    comp_suffix = "_compHist" if compress_history else ""
    filter_suffix = f"_f_{ocr_filter_strategy}"
    if ocr_filter_strategy == "weighted":
        filter_suffix += f"_a{alpha}"
    ablation_suffix = "_abl_no_reorder_no_action" if ablation_no_order_no_action else ""
    model_tag = os.path.basename(model_name.rstrip("/"))
    source_tag = 'full' if max_source_length is None else max_source_length
    length_suffix = f"_src{source_tag}_tgt{max_target_length}" if (max_source_length, max_target_length) != (1024, 64) else ""
    save_dir = f"{ckpt_base}/{model_tag}_hist{max_history_steps}_topk{top_k}_ot{ocr_thresh}_bs{batch_size}_ga{gradient_accumulation_steps}_gn{max_grad_norm}_ep{epochs}{comp_suffix}{filter_suffix}{note_suffix}{ablation_suffix}{length_suffix}"
    if context_mode in EVIDENCE_MODES:
        save_dir = f'{ckpt_base}/{model_tag}_{context_version(context_mode)}_src{source_tag}_tgt{max_target_length}_ot{ocr_thresh}_bs{batch_size}_ga{gradient_accumulation_steps}_gn{max_grad_norm}_ep{epochs}{note_suffix}'
    if context_mode in {'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'}:
        import hashlib
        settings_hash = hashlib.sha256(json.dumps(context_options(context_mode, max_source_length), sort_keys=True).encode()).hexdigest()[:10]
        save_dir += f'_cfg{settings_hash}'
    if removes_debug_overlay(context_mode, dataset_mode, keep_debug_overlay):
        save_dir += "_cleanOCR"
    if precision != 'fp32':
        save_dir += f'_{precision}'
    if eval_steps:
        save_dir += f'_ev{eval_steps}'
    save_dir += f'_lrpat{lr_patience}_earlystop{patience}_tokenmean'
    if distributed.world_size() > 1:
        save_dir += f'_ddp{distributed.world_size()}'
    os.makedirs(save_dir, exist_ok=True)

    best_ckpt_path = os.path.join(save_dir, "best_model.pth")
    last_ckpt_path = os.path.join(save_dir, 'last_checkpoint.pt')
    complete_path = os.path.join(save_dir, 'training_complete.json')
    timing_path = os.path.join(save_dir, 'training_timing.json')
    legacy_complete = not eval_steps and not os.path.exists(last_ckpt_path)
    if not resume_from_checkpoint and os.path.exists(best_ckpt_path) and (
            os.path.exists(complete_path) or legacy_complete):
        if distributed.primary():
            save_prompt_length_stats(save_dir, prompt_stats)
            if output_dir and os.path.realpath(output_dir) != os.path.realpath(save_dir):
                save_prompt_length_stats(output_dir, prompt_stats)
        print(f"✅ 已存在训练好的模型: {best_ckpt_path}，跳过训练")
        return save_dir
    if not resume_from_checkpoint and (os.path.exists(last_ckpt_path) or os.path.exists(best_ckpt_path)):
        raise ValueError(f'Unfinished training in {save_dir}. '
                         'Use --resume_from_checkpoint auto to continue from the latest checkpoint.')

    if v5:
        from ocr_v5_monitor import build_monitor
        with distributed.primary_first():
            monitor = build_monitor(train_clean=train_clean, test_data_path=test_data_path,
                test_ocr_path=test_ocr_path, tokenizer=model.tokenizer, max_source_length=max_source_length,
                max_target_length=max_target_length, batch_size=batch_size, seed=seed, ocr_thresh=ocr_thresh,
                remove_debug_overlay=removes_debug_overlay(context_mode, dataset_mode, keep_debug_overlay),
                directory=save_dir, interval=test_loss_every, evaluate=evaluate_validation, device=device)
        if output_dir:
            monitor.mirror_directory = Path(output_dir)
        if not resume_from_checkpoint and distributed.primary():
            preview_counts = train_dataset.export_preview(save_dir)
            print(f'v5 OCR before/after previews: {preview_counts}; {save_dir}/ocr_augmentation_preview.jsonl')

    run_config = dict(
        phase="train", model=model_name, dataset=dataset_mode, seed=seed,
        train_original_data_path=train_original_data_path,
        val_original_data_path=val_original_data_path, ocr_root=ocr_root,
        val_ocr_data_path=val_ocr_data_path, train_sample=train_sample, val_sample=val_sample,
        train_episodes=len(train_dataset), val_episodes=len(val_dataset),
        max_history_steps=max_history_steps, top_k=top_k, ocr_thresh=ocr_thresh,
        ocr_filter_strategy=ocr_filter_strategy, alpha=alpha, compress_history=compress_history,
        ablation_no_order_no_action=ablation_no_order_no_action, epochs=epochs,
        batch_size=batch_size, gradient_accumulation_steps=gradient_accumulation_steps,
        effective_batch_size=effective_batch_size, max_grad_norm=max_grad_norm,
        gradient_checkpointing=gradient_checkpointing,
        precision=precision, tokenization='once_unpadded_in_memory', log_every=log_every,
        eval_steps=eval_steps, eval_step_unit='optimizer_update', patience=patience,
        patience_unit='validation_check', scheduler_unit='validation_check',
        lr_patience=lr_patience, lr_decay_factor=0.5, lr_threshold=0.0,
        validation_loss_reduction='mean_over_nonignored_target_tokens',
        preprocessing_seconds=preprocessing_seconds, tokenization_seconds=tokenization_seconds,
        optimizer_steps_per_epoch=math.ceil(len(train_loader) / gradient_accumulation_steps),
        max_source_length=max_source_length, max_target_length=max_target_length,
        remove_debug_overlay=removes_debug_overlay(context_mode, dataset_mode, keep_debug_overlay),
        context_mode=context_mode, context_version=context_version(context_mode),
        context_options=context_options(context_mode, max_source_length),
        target_schema=V3_TARGET_SCHEMA if context_mode == 'evidence_v3' else 'free_text',
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
    if distributed.active():
        run_config.update(world_size=distributed.world_size(), distributed_backend=torch.distributed.get_backend(),
                          train_sampler='DistributedSampler; pad to equal rank lengths',
                          train_padding_per_epoch=train_sampler.total_size-len(train_dataset),
                          training_loss_reduction='token_mean_across_ranks; mean_over_accumulated_microbatches')
    if v5:
        run_config.update(tokenization='clean_once; augmented_sources_per_epoch',
                          ocr_augmentation=train_dataset.summary, test_loss_monitor=monitor.metadata)

    train_model = (DistributedDataParallel(
        model, device_ids=[device.index] if device.type == 'cuda' else None,
        broadcast_buffers=False, find_unused_parameters=False) if distributed.active() else model)
    if distributed.active():
        torch.manual_seed(seed + distributed.rank())

    best_val_loss = float('inf')
    best_global_step = 0
    epoch_history = []
    validation_history = []
    validations_no_improve = 0
    global_step = 0
    start_epoch = 0
    next_batch = 0
    resume_state = None
    completed = False
    stop_reason = None

    if resume_from_checkpoint:
        timer.switch('resume_loading')
        resume_path = last_ckpt_path if resume_from_checkpoint == 'auto' else resume_from_checkpoint
        if os.path.isdir(resume_path):
            resume_path = os.path.join(resume_path, 'last_checkpoint.pt')
        if os.path.realpath(os.path.dirname(resume_path)) != os.path.realpath(save_dir):
            raise ValueError(f'Resume from this run directory: {save_dir}; keep the original training arguments')
        # These files are produced locally by this trainer and contain optimizer/RNG state.
        resume_state = torch.load(resume_path, map_location='cpu', weights_only=False)
        if resume_state.get('format_version') != 1:
            raise ValueError('Expected last_checkpoint.pt with complete training state, not model weights')
        ignored = {'preprocessing_seconds', 'tokenization_seconds', 'log_every'}
        mismatches = {key: (resume_state['run_config'].get(key), value)
                      for key, value in run_config.items()
                      if key not in ignored and resume_state['run_config'].get(key) != value}
        if mismatches:
            raise ValueError(f'Resume configuration differs from checkpoint: {mismatches}')
        model.load_state_dict(resume_state['model_state_dict'])
        optimizer.load_state_dict(resume_state['optimizer_state_dict'])
        scheduler.load_state_dict(resume_state['scheduler_state_dict'])
        start_epoch, next_batch = resume_state['epoch'], resume_state['next_batch']
        global_step = resume_state['global_step']
        best_val_loss, best_global_step = resume_state['best_val_loss'], resume_state['best_global_step']
        validations_no_improve = resume_state['validations_no_improve']
        epoch_history, validation_history = resume_state['epoch_history'], resume_state['validation_history']
        if distributed.active():
            rank_states = resume_state.get('rank_states', [])
            if len(rank_states) != distributed.world_size():
                raise ValueError('Resume requires the same DDP world size and per-rank states')
            resume_state.update(rank_states[distributed.rank()])
            del resume_state['rank_states']
        if monitor:
            monitor.history = resume_state.get('diagnostic_history', [])
            augmentation_counts = Counter(resume_state.get('augmentation_counts', {}))
        completed = resume_state['completed']
        stop_reason = resume_state['stop_reason']
        last_timing = timer.restore(resume_state, timing_path)
        if last_timing and validation_history and last_timing['global_step'] == global_step:
            validation_history[-1]['Save_Seconds'] = last_timing['save_seconds']
        # Epoch validation/save totals include EVERY validation check in that epoch.
        for row in epoch_history:
            checks = [v for v in validation_history if v['Epoch'] == row['Epoch']]
            row['Val_Seconds'] = sum(v['Val_Seconds'] for v in checks)
            row['Save_Seconds'] = sum(v['Save_Seconds'] for v in checks)
        # Recover a best-weight write interrupted after the full state was committed.
        if best_global_step == global_step and distributed.primary():
            atomic_torch_save(model.state_dict(), best_ckpt_path)
        restore_rng_state(resume_state['rng_state'])
        # Retain only the small counters needed to finish a partial epoch.
        for key in ('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'rng_state'):
            del resume_state[key]
        print(f'Resuming at global step {global_step}, epoch {start_epoch+1}, microbatch {next_batch}')
        timer.switch('setup')

    if distributed.primary():
        save_run_config(save_dir, **run_config)
        if context_mode in {'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'}:
            model.tokenizer.save_pretrained(Path(save_dir) / 'tokenizer')
        save_prompt_length_stats(save_dir, prompt_stats)
        if output_dir and os.path.realpath(output_dir) != os.path.realpath(save_dir):
            save_prompt_length_stats(output_dir, prompt_stats)
        write_loss_history(save_dir, epoch_history, validation_history)
    if monitor:
        monitor.write()
    if distributed.primary():
        timer.write(timing_path)

    with timer.recording(timing_path) if distributed.primary() else nullcontext():
        if monitor and not resume_from_checkpoint:
            timer.switch('test_diagnostics')
            monitor.run(model, device, precision, 0, 0)
        print("\n🚀 开始纯文本序列端到端微调...")
        for epoch in tqdm(range(start_epoch, epochs) if not completed else [],
                          desc=f"🚀 总体进度 [{note}]", position=0, disable=not distributed.primary()):
            # ---------------- 训练阶段 ----------------
            model.train()
            synchronize(device)
            train_generator.manual_seed(seed + epoch)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if v5:
                train_dataset.set_epoch(epoch)
                print('v5 epoch augmentation quota: ' + json.dumps(train_dataset.epoch_summary), flush=True)
            partial = resume_state if epoch == start_epoch and next_batch else None
            total_train_loss = torch.tensor(partial['total_train_loss'] if partial else 0.,
                                            device=device, dtype=torch.float64)
            train_batches = partial['train_batches'] if partial else 0
            train_seconds = partial['train_seconds'] if partial else 0.
            timer.switch('training')
            segment_started = time.perf_counter()

            train_bar = tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}", position=1, leave=False, disable=not distributed.primary())
            optimizer.zero_grad(set_to_none=True)
            num_train_batches = len(train_loader)
            for batch_index, batch in enumerate(train_bar):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                if v5:
                    count_batch(augmentation_counts, batch['augmentations'])
                inputs = batch["inputs"]
                targets = batch["targets"]

                if not inputs: continue

                update = is_optimizer_step(batch_index, num_train_batches, gradient_accumulation_steps)
                sync_context = train_model.no_sync() if distributed.active() and not update else nullcontext()
                with sync_context:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == 'bf16'):
                        loss = train_model(encoded_batch=batch)
                    backward_loss, reported_loss = distributed.token_weighted_loss(loss, batch['labels'])
                    window_size = accumulation_window_size(
                        batch_index, num_train_batches, gradient_accumulation_steps,
                    )
                    (backward_loss / window_size).backward()

                if update:
                    if max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                total_train_loss += reported_loss.double()
                train_batches += 1
                if (batch_index + 1) % log_every == 0 or batch_index + 1 == num_train_batches:
                    train_bar.set_postfix({'loss': f"{loss.item():.4f}",
                                           'global_step': global_step}, refresh=False)

                epoch_end = batch_index + 1 == num_train_batches
                validation_due = update and (epoch_end or (eval_steps and global_step % eval_steps == 0))
                if update and monitor and monitor.due(global_step) and not validation_due:
                    synchronize(device)
                    train_seconds += time.perf_counter() - segment_started
                    timer.switch('test_diagnostics')
                    monitor.run(model, device, precision, epoch, global_step)
                    timer.switch('training')
                    segment_started = time.perf_counter()
                if not validation_due:
                    continue
                synchronize(device)
                train_interval_seconds = time.perf_counter() - segment_started
                train_seconds += train_interval_seconds
                avg_train_loss = total_train_loss.item() / train_batches
                timer.switch('validation')
                avg_val_loss, val_seconds = evaluate_validation(
                    model, val_loader, device, precision, epoch, global_step, show_samples=epoch_end,
                )
                timer.switch('setup')
                improved = avg_val_loss < best_val_loss
                if improved:
                    best_val_loss, best_global_step = avg_val_loss, global_step
                    validations_no_improve = 0
                else:
                    validations_no_improve += 1
                previous_lr = optimizer.param_groups[0]['lr']
                scheduler.step(avg_val_loss)
                current_lr = optimizer.param_groups[0]['lr']
                lr_reduced = current_lr < previous_lr
                early_stopped = validations_no_improve >= patience
                completed = early_stopped or (epoch_end and epoch + 1 == epochs)
                stop_reason = 'early_stopping' if early_stopped else 'max_epochs' if completed else None
                if monitor and (monitor.due(global_step) or completed):
                    timer.switch('test_diagnostics')
                    monitor.run(model, device, precision, epoch, global_step)
                    timer.switch('setup')
                record = dict(Global_Step=global_step, Epoch=epoch+1, Microbatch=batch_index+1,
                              Train_Loss=avg_train_loss, Val_Loss=avg_val_loss, Learning_Rate=current_lr,
                              Val_Seconds=val_seconds, Save_Seconds=0., Is_Best=improved, Is_Epoch_End=epoch_end,
                              LR_Reduced=lr_reduced, LR_Bad_Validations=scheduler.num_bad_epochs,
                              Early_Stop_Bad_Validations=validations_no_improve, Early_Stopped=early_stopped,
                              Train_Interval_Seconds=train_interval_seconds, Train_Epoch_Seconds=train_seconds,
                              Elapsed_Wall_Seconds=timer.snapshot()['cumulative_wall_seconds'],
                              Validated_At_UTC=utc_now())
                validation_history.append(record)
                epoch_checks = [v for v in validation_history if v['Epoch'] == epoch+1]
                if epoch_end:
                    epoch_history.append(dict(
                        Epoch=epoch+1, Train_Loss=avg_train_loss, Val_Loss=avg_val_loss,
                        Learning_Rate=current_lr, Train_Seconds=train_seconds,
                        Val_Seconds=sum(v['Val_Seconds'] for v in epoch_checks),
                        Save_Seconds=sum(v['Save_Seconds'] for v in epoch_checks),
                        Train_Examples_Per_Second=len(train_dataset)/train_seconds,
                        Global_Step=global_step,
                    ))

                timer.switch('checkpoint_save')
                save_started = time.perf_counter()
                rank_states = distributed.gather_objects(dict(
                    rng_state=capture_rng_state(),
                    total_train_loss=0. if epoch_end else total_train_loss.item(),
                    train_batches=0 if epoch_end else train_batches,
                    train_seconds=0. if epoch_end else train_seconds,
                    augmentation_counts=dict(augmentation_counts)))
                global_augmentation_counts = Counter()
                for rank_state in rank_states:
                    global_augmentation_counts.update(rank_state['augmentation_counts'])
                if distributed.primary():
                    atomic_torch_save(dict(
                        format_version=1, run_config=run_config, model_state_dict=model.state_dict(),
                        optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                        rng_state=rank_states[0]['rng_state'], epoch=epoch+1 if epoch_end else epoch,
                        **(dict(rank_states=rank_states) if distributed.active() else {}),
                        next_batch=0 if epoch_end else batch_index+1, global_step=global_step,
                        total_train_loss=0. if epoch_end else total_train_loss.item(),
                        train_batches=0 if epoch_end else train_batches,
                        train_seconds=0. if epoch_end else train_seconds,
                        best_val_loss=best_val_loss, best_global_step=best_global_step,
                        validations_no_improve=validations_no_improve, epoch_history=epoch_history,
                        validation_history=validation_history, completed=completed, stop_reason=stop_reason,
                        timing_state=timer.checkpoint_state(global_step),
                        **(dict(diagnostic_history=monitor.history, augmentation_counts=dict(global_augmentation_counts))
                           if monitor else {}),
                    ), last_ckpt_path)
                    if improved:
                        atomic_torch_save(model.state_dict(), best_ckpt_path)
                    save_seconds = time.perf_counter() - save_started
                    timer.switch('reporting')
                    record['Save_Seconds'] = save_seconds
                    if epoch_end:
                        epoch_history[-1]['Save_Seconds'] = sum(v['Save_Seconds'] for v in epoch_checks)
                    timer.last_validation_timing = dict(global_step=global_step, save_seconds=save_seconds)
                    write_loss_history(save_dir, epoch_history, validation_history)
                    if v5:
                        augmentation_report = dict(train_dataset.summary, counts=dict(global_augmentation_counts),
                            epoch_quota=train_dataset.epoch_summary,
                            effective_rate=global_augmentation_counts['applied']/max(1, global_augmentation_counts['seen']))
                        Path(save_dir, 'ocr_augmentation_stats.json').write_text(
                            json.dumps(augmentation_report, ensure_ascii=False, indent=2) + '\n')
                        tqdm.write(f'OCR augmentation: {global_augmentation_counts["applied"]}/{global_augmentation_counts["seen"]} '
                                   f'({augmentation_report["effective_rate"]:.1%}) applied; '
                                   f'add={global_augmentation_counts["applied_add"]}, '
                                   f'delete={global_augmentation_counts["applied_delete"]}, '
                                   f'modify={global_augmentation_counts["applied_modify"]}')
                    timing = timer.write(timing_path)
                    tqdm.write(f'Epoch {epoch+1} | Global Step {global_step} | '
                               f'Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | '
                               f'LR: {current_lr} | saved last_checkpoint.pt' + (' + best_model.pth' if improved else ''))
                    if lr_reduced:
                        tqdm.write(f'LR reduced: {previous_lr} -> {current_lr}; '
                                   f'{lr_patience} consecutive validation checks without improvement')
                    tqdm.write(f'Train interval: {train_interval_seconds:.1f}s; validation: {val_seconds:.1f}s; '
                               f'save: {save_seconds:.1f}s; cumulative wall: {timing["cumulative_wall_seconds"]:.1f}s')
                distributed.barrier()
                if early_stopped:
                    tqdm.write(f'Early stopping at global step {global_step}: '
                               f'no validation improvement for {patience} validation checks')
                    break
                timer.switch('training')
                segment_started = time.perf_counter()

            next_batch = 0
            if completed:
                break

        if distributed.primary():
            # ================= 结尾画图部分 =================
            timer.switch('reporting')
            plt.figure(figsize=(10, 6))
            plt.plot([row['Global_Step'] for row in validation_history],
                     [row['Train_Loss'] for row in validation_history], marker='.', color='b', label='Train Loss (epoch so far)')
            plt.plot([row['Global_Step'] for row in validation_history],
                     [row['Val_Loss'] for row in validation_history], marker='.', color='r', label='Val Loss')
            plt.title(f'{model_name} Fine-tuning (hist{max_history_steps}_topk{top_k}_ot{ocr_thresh})', fontsize=14)
            plt.xlabel('Optimizer Step', fontsize=14)
            plt.ylabel('Loss', fontsize=14)
            plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.legend(fontsize=12)

            plot_path = os.path.join(save_dir, "loss_curve.png")
            plt.savefig(plot_path, bbox_inches='tight', dpi=300)
            plt.close()
            if monitor:
                monitor.plot(validation_history)
                print(f'Domain loss curves: {save_dir}/domain_loss_curve.png; values: domain_loss.csv')
            timing = timer.write(timing_path, status='completed')
            with open(complete_path, 'w') as handle:
                json.dump(dict(completed=True, global_step=global_step, best_global_step=best_global_step,
                               best_val_loss=best_val_loss, stop_reason=stop_reason,
                               validations_no_improve=validations_no_improve,
                               timing_report='training_timing.json',
                               cumulative_wall_seconds=timing['cumulative_wall_seconds'],
                               current_session_wall_seconds=timing['current_session']['wall_seconds']), handle, indent=2)
            print(f"\n🎉 训练结束！图表保存在: {plot_path}")
            print(f'Timing: {timing_path}; this session {timing["current_session"]["wall_seconds"]:.1f}s; '
                  f'cumulative {timing["cumulative_wall_seconds"]:.1f}s; phases={timing["cumulative_seconds"]}')

    distributed.barrier()
    return save_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Text-T5 GUI Intent Prediction")
    parser.add_argument("--ocr_root", type=str, default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/train")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--note", type=str, default="only_ocr")
    parser.add_argument("--subset", type=int, default=-1)
    parser.add_argument('--patience', '--early_stopping_patience', '--early-stopping-patience',
                        dest='patience', type=int, default=15,
                        help='Stop after N consecutive validation checks without a new best; default: 15')
    parser.add_argument("--batch_size", type=int, default=8) # 纯文本方案显存占用很小，Batch 可以开大
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Accumulate this many microbatches before each optimizer update")
    parser.add_argument("--max_grad_norm", type=float, default=1.0,
                        help="Clip gradient norm before optimizer.step; 0 disables clipping")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Recompute activations during backward to reduce long-context GPU memory")
    parser.add_argument('--precision', choices=['fp32', 'bf16'], default='fp32',
                        help='Training precision; fp32 preserves prior numerics, bf16 enables CUDA mixed precision')
    parser.add_argument('--log_every', type=int, default=20,
                        help='Read GPU loss and update training metrics once per N microbatches')
    parser.add_argument('--eval_steps', '--eval-steps', type=int, default=None,
                        help='Validate and save every N optimizer updates, plus epoch end; '
                             '0 = epoch end only; default: 200 for action_delta/action_delta_v2/concat, 0 otherwise')
    parser.add_argument('--lr_patience', '--lr-patience', type=int, default=5,
                        help='Halve learning rate after N consecutive validation checks without a new best')
    parser.add_argument('--test_loss_every', type=int, default=500,
                        help='v5 only: clean official IDD/non_IDD diagnostics every N optimizer updates')
    parser.add_argument('--resume_from_checkpoint', nargs='?', const='auto', default=None,
                        help='Resume full training state from last_checkpoint.pt or its directory; '
                             'omit the value to use this run directory')
    parser.add_argument("--model", type=str, default="t5-small", help="t5-small, t5-base, 或 bart-base")
    parser.add_argument("--ocr_thresh", type=float, default=0.9)
    parser.add_argument("--max_history_steps", type=int, default=3, help="Number of previous screen steps to include")
    parser.add_argument("--top_k", type=int, default=15, help="Number of UI elements near action point to keep")
    parser.add_argument("--compress_history", action="store_true", help="Remove SCROLL steps from history")
    parser.add_argument("--seed", type=int, default=42)
    # 推理相关参数
    parser.add_argument("--skip_inference", action="store_true", help="跳过训练后的推理阶段")
    parser.add_argument("--only_inference", action="store_true", help="仅推理模式：跳过训练，加载已有 checkpoint 进行推理并测量能耗")
    parser.add_argument('--allow_context_implementation_mismatch', action='store_true',
                        help='Allow and record only context code hash differences after input '
                             'compatibility has been checked; all behavioral settings remain strict')
    parser.add_argument("--checkpoint_path", type=str, default=None, help="仅推理模式下，指定 checkpoint 目录或 .pth 文件路径")
    parser.add_argument("--test_original_data_path", type=str, default="/data/zhanyirui/gui/android_in_the_zoo/test")
    parser.add_argument("--test_ocr_data_path", type=str, default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test")
    parser.add_argument("--eval_decode", type=str, default="beam", choices=["beam", "greedy", "sample"])
    parser.add_argument(
        "--eval_do_sample",
        type=int,
        default=1,
        choices=[0, 1],
        help="仅在 --eval_decode sample 时生效；0=关闭采样(确定性解码)，1=开启采样",
    )
    parser.add_argument("--eval_num_beams", type=int, default=4)
    parser.add_argument("--eval_temperature", type=float, default=0.7)
    parser.add_argument("--eval_top_p", type=float, default=0.9)
    parser.add_argument('--no_repeat_ngram_size', '--no-repeat-ngram-size', type=int, default=None,
                        help='Generation-only repeated n-gram ban: 0 disables it; '
                             'default 0 for action_delta_v3/action_delta_v4/evidence_v3, 2 for other modes')
    parser.add_argument("--dataset", type=str, default="aitz", choices=["aitz", "android_control", "androidworld", "memgui3k"],
                        help="Dataset mode: aitz, android_control, androidworld, memgui3k")
    parser.add_argument("--train_sample", type=int, default=-1,
                        help="Number of training samples to randomly select (seed=42), -1 = use all")
    parser.add_argument("--test_sample", type=int, default=-1,
                        help="Number of test samples to randomly select (seed=42), -1 = use all")
    parser.add_argument("--ocr_filter_strategy", type=str, default="anchor",
                        choices=["anchor", "random", "top_down", "weighted", "none"],
                        help="OCR filter strategy: anchor (around action), random, top_down, weighted, none")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight for weighted strategy: alpha*top_k from top_down, (1-alpha)*top_k from anchor")
    parser.add_argument("--ablation_no_order_no_action", action="store_true",
                        help="Ablation: skip spatial reordering and skip action descriptions in prompts")
    parser.add_argument("--ckpt_base", type=str, default="./checkpoints",
                        help="Base directory for saving checkpoints")
    parser.add_argument("--skip_energy_tracking", action="store_true",
                        help="Skip optional CodeCarbon measurement during inference")
    add_data_arguments(parser)
    parser.add_argument('--context_mode',
                        choices=['legacy', 'evidence', 'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'concat'],
                        default='legacy',
                        help='legacy uses last-N/top-K; evidence preserves v1; '
                             'evidence_v2 denoises blocks; evidence_v3 models state transitions '
                             'and uses factored intent targets; action_delta uses OCR-only '
                             'action deltas with a natural-language intent target; action_delta_v2 '
                             'uses natural-language TOP/MIDDLE/BOTTOM updates and truncates '
                             'model inputs to --max_source_length; action_delta_v4 adds same-row top1, '
                             'native TYPE text and action regions; action_delta_v3/v4 protect '
                             'the instruction prefix and encodes newlines; action_delta_v5 adds '
                             'training-only OCR augmentation and clean test loss diagnostics; concat joins '
                             'all OCR lines and each page action in trajectory order')

    args = parser.parse_args()
    if args.batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        parser.error("--batch_size and --gradient_accumulation_steps must be positive")
    if args.max_grad_norm < 0:
        parser.error("--max_grad_norm must be non-negative")
    if args.no_repeat_ngram_size is not None and args.no_repeat_ngram_size < 0:
        parser.error('--no_repeat_ngram_size must be non-negative')
    if args.lr_patience <= 0:
        parser.error('--lr_patience must be positive')
    if args.eval_steps is not None and args.eval_steps < 0:
        parser.error('--eval_steps must be non-negative')
    if args.epochs <= 0 or args.patience <= 0:
        parser.error('--epochs and --patience must be positive')
    configure_androidworld_defaults(args, parser)

    if args.only_inference:
        # ==================== 仅推理模式 + 能耗测量 ====================
        if args.checkpoint_path is None:
            print("❌ --only_inference 模式下必须指定 --checkpoint_path")
            exit(1)

        # 解析 checkpoint 目录：如果传入的是 .pth 文件，取其所在目录；否则视为目录
        ckpt_path = args.checkpoint_path
        if os.path.isfile(ckpt_path):
            save_dir = os.path.dirname(ckpt_path)
        elif os.path.isdir(ckpt_path):
            save_dir = ckpt_path
            ckpt_path = os.path.join(save_dir, "best_model.pth")
        else:
            print(f"❌ checkpoint_path 不存在: {args.checkpoint_path}")
            exit(1)

        _, result_dir = inference_paths(save_dir, ckpt_path, args.output_dir, args.dataset)
        tracker = None
        if not args.skip_energy_tracking:
            from codecarbon import EmissionsTracker

            tracker = EmissionsTracker(
                project_name="T5_Inference_Carbon",
                output_dir=str(result_dir),
                output_file="emissions.csv",
            )
            tracker.start()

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
            ablation_no_order_no_action=args.ablation_no_order_no_action,
            checkpoint_path=args.checkpoint_path,
            output_dir=args.output_dir,
            seed=args.seed,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            keep_debug_overlay=args.keep_debug_overlay,
            context_mode=args.context_mode,
            allow_context_implementation_mismatch=args.allow_context_implementation_mismatch,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )

        if tracker is None:
            raise SystemExit(0)
        emissions_raw = tracker.stop()
        emissions_csv = os.path.join(result_dir, "emissions.csv")

        # 从 CSV 读取实测电量 (kWh)，用中国碳强度重算排放（geo-IP 被代理劫持不可靠）
        import csv as _csv
        CHINA_CARBON_INTENSITY = 474  # g CO₂eq / kWh
        kwh = 0.0
        with open(emissions_csv, 'r') as f:
            rows = list(_csv.DictReader(f))
            if rows:
                kwh = float(rows[-1].get("energy_consumed", 0))
        emissions_corrected = kwh * CHINA_CARBON_INTENSITY / 1000  # kg

        print(f"\n⚡ 实测总用电: {kwh:.6f} kWh")
        print(f"⚡ 碳排放 (中国电网 {CHINA_CARBON_INTENSITY} gCO₂/kWh): {emissions_corrected*1000:.4f} g CO₂eq")

        predictions_path = os.path.join(result_dir, "predictions.json")
        num_inferences = 0
        if os.path.exists(predictions_path):
            with open(predictions_path, 'r') as f:
                preds = json.load(f)
            num_inferences = len(preds)
            co2_per_1k = emissions_corrected * 1000 / num_inferences * 1000 if num_inferences else 0
            print(f"📊 推理样本数: {num_inferences}")
            print(f"📊 归一化能耗: {co2_per_1k:.2f} g CO₂eq / 1000 inferences")

        summary = {
            "total_energy_kwh": round(kwh, 8),
            "raw_emissions_kg_co2eq": round(emissions_raw, 10),
            "corrected_emissions_kg_co2eq": round(emissions_corrected, 10),
            "corrected_emissions_g_co2eq": round(emissions_corrected * 1000, 4),
            "carbon_intensity_used_g_per_kwh": CHINA_CARBON_INTENSITY,
            "num_inferences": num_inferences,
            "per_1k_inferences_g_co2eq": round(co2_per_1k, 2) if num_inferences > 0 else None,
            "checkpoint_path": ckpt_path,
            "model_name": args.model,
            "dataset": args.dataset,
        }
        summary_path = os.path.join(result_dir, "emissions_summary.json")
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"📁 能耗摘要已保存: {summary_path}")

    else:
        # ==================== 正常训练 + 推理模式 ====================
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
            ablation_no_order_no_action=args.ablation_no_order_no_action,
            ckpt_base=args.ckpt_base,
            train_original_data_path=args.train_original_data_path,
            val_original_data_path=args.val_original_data_path,
            val_ocr_data_path=args.val_ocr_data_path,
            val_sample=args.val_sample,
            max_source_length=args.max_source_length,
            max_target_length=args.max_target_length,
            keep_debug_overlay=args.keep_debug_overlay,
            context_mode=args.context_mode,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_grad_norm=args.max_grad_norm,
            gradient_checkpointing=args.gradient_checkpointing,
            precision=args.precision, log_every=args.log_every, eval_steps=args.eval_steps,
            resume_from_checkpoint=args.resume_from_checkpoint,
            lr_patience=args.lr_patience,
            test_data_path=args.test_original_data_path, test_ocr_path=args.test_ocr_data_path,
            test_loss_every=args.test_loss_every,
            output_dir=args.output_dir,
        )

        is_primary = distributed.primary()
        if distributed.active():
            distributed.barrier()
            torch.distributed.destroy_process_group()
        if not is_primary:
            raise SystemExit(0)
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
                ablation_no_order_no_action=args.ablation_no_order_no_action,
                output_dir=args.output_dir,
                seed=args.seed,
                max_source_length=args.max_source_length,
                max_target_length=args.max_target_length,
                keep_debug_overlay=args.keep_debug_overlay,
                context_mode=args.context_mode,
                allow_context_implementation_mismatch=args.allow_context_implementation_mismatch,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            )
