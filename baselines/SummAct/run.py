#!/usr/bin/env python3
"""
SummAct baseline for GUI intent prediction — strict reproduction.

Two-stage pipeline (exactly matching original SummAct):
  Stage 1 (create_steps.py): LLM generates sub-intentions from actions
  Stage 2 (run.py): Fine-tune causal LM with weighted NTP loss

Original SummAct: Zhang et al., CHI 2025 — "SummAct: Uncovering User Intentions
Through Interactive Behaviour Summarisation"

Usage:
  # Full pipeline (generate steps + train + inference)
  python run.py --dataset aitz

  # Skip step generation (use pre-existing steps)
  python run.py --dataset aitz --skip_step_gen

  # Inference only
  python run.py --dataset aitz --only_inference --checkpoint_dir ./checkpoints/SummAct_...
"""

import os
import sys
import csv
import json
import time
import random
import argparse

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from accelerate import Accelerator
from accelerate import FullyShardedDataParallelPlugin
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, CPUOffload, StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from functools import partial

# Proxy for API access if needed
os.environ["http_proxy"] = "http://127.0.0.1:1239"
os.environ["https_proxy"] = "http://127.0.0.1:1239"

sys.path.insert(0, os.path.dirname(__file__))
from summact_dataset import SummActPromptDataset
from summact_model import SummActModel


def _is_main_process() -> bool:
    """Check whether this is the main (rank-0) process in distributed mode."""
    local_rank = os.environ.get("LOCAL_RANK", None)
    if local_rank is not None:
        return int(local_rank) == 0
    return True


def _compact_model_tag(model_name_or_path: str) -> str:
    return model_name_or_path.replace("/", "_")


# ============================================================
# Stage 1: Generate sub-intentions (steps)
# ============================================================

def run_step_generation(args):
    """Run create_steps.py to generate sub-intentions for train/test splits."""
    from preprocess.create_steps import StepsGenerator

    prompt_file = os.path.join(os.path.dirname(__file__), "prompts", "steps_generation_prompt.txt")

    for split in ["train", "test"]:
        if args.dataset == "android_control":
            orig = f"/data/zhanyirui/gui/Android-Control/{split}"
            ocr = f"/data/zhanyirui/gui/Android-Control_ocr_results/{split}"
        else:
            orig = f"/data/zhanyirui/gui/android_in_the_zoo/{split}"
            ocr = f"/data/zhanyirui/gui/android_in_the_zoo_ocr_results/{split}"

        out = os.path.join(os.path.dirname(__file__), "data", "steps", args.dataset, split)
        print(f"\n[SummAct Stage 1] Generating steps for {split}...")
        gen = StepsGenerator(
            model_name_or_path=args.steps_model or args.model,
            steps_prompt_file=prompt_file,
            max_history_steps=args.max_history_steps,
            top_k=args.top_k,
            ocr_thresh=args.ocr_thresh,
            compress_history=args.compress_history,
            dataset_mode=args.dataset,
        )
        gen.process_split(orig, ocr, out, split=split)
        # Free memory
        del gen
        torch.cuda.empty_cache()


# ============================================================
# Stage 2: Training
# ============================================================

def train(args):
    start_time = time.time()

    # Read process info from env (set by accelerate launch)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = local_rank == 0
    distributed = world_size > 1

    torch.manual_seed(args.seed + local_rank)
    random.seed(args.seed + local_rank)

    if is_main:
        print(f"[SummAct Stage 2] Device: cuda:{local_rank}")
        print(f"[SummAct Stage 2] Distributed: {world_size} process(es)")
        print(f"[SummAct Stage 2] Model: {args.model}")
        print(f"[SummAct Stage 2] Dataset: {args.dataset}")
        print(f"[SummAct Stage 2] Action weight: {args.action_weight}")

    # Paths
    prompt_file = os.path.join(os.path.dirname(__file__), "prompts", "intent_summarisation_prompt.txt")
    steps_dir = args.steps_dir or os.path.join(
        os.path.dirname(__file__), "data", "steps", args.dataset, "train")

    if args.dataset == "android_control":
        data_path = "/data/zhanyirui/gui/Android-Control/train"
        ocr_path = "/data/zhanyirui/gui/Android-Control_ocr_results/train"
    else:
        data_path = "/data/zhanyirui/gui/android_in_the_zoo/train"
        ocr_path = args.ocr_root or "/data/zhanyirui/gui/android_in_the_zoo_ocr_results/train"

    if is_main:
        print(f"[SummAct Stage 2] Train data: {data_path}")
        print(f"[SummAct Stage 2] Steps dir: {steps_dir}")

    # Build dataset
    dataset = SummActPromptDataset(
        prompt_file=prompt_file,
        original_root=data_path,
        ocr_root=ocr_path,
        steps_json_dir=steps_dir,
        max_history_steps=args.max_history_steps,
        top_k=args.top_k,
        ocr_thresh=args.ocr_thresh,
        compress_history=args.compress_history,
        dataset_mode=args.dataset,
        ocr_filter_strategy=args.ocr_filter_strategy,
        alpha=args.alpha,
        max_samples=args.train_sample if args.train_sample > 0 else None,
    )

    if args.subset > 0:
        dataset.dataset = dataset.dataset[:args.subset]
        if is_main:
            print(f"[SummAct Stage 2] Subset mode: {args.subset} samples")

    # Split train/val
    total = len(dataset)
    val_size = max(1, int(0.1 * total))
    train_size = total - val_size
    train_ds = dataset.dataset[:train_size]
    val_ds = dataset.dataset[train_size:]
    if is_main:
        print(f"[SummAct Stage 2] Split: train={train_size}, val={val_size}")

    # Shard training data across processes
    if distributed:
        # All ranks must have the SAME number of samples to keep FSDP
        # all-gather operations synchronized across training + validation.
        per_process = len(train_ds) // world_size
        start = local_rank * per_process
        end = start + per_process  # all ranks get exactly per_process
        train_ds = train_ds[start:end]
        if is_main:
            print(f"[SummAct Stage 2] Per-process train samples: {per_process}"
                  f" (dropped {total - world_size * per_process} to align)")

    # ---- Initialize model (CPU first) ----
    if is_main:
        print(f"[SummAct Stage 2] Loading model: {args.model}")
    model = SummActModel(
        model_name_or_path=args.model,
        max_seq_length=args.max_seq_length,
        max_target_length=args.max_target_length,
        action_weight=args.action_weight,
    )

    # Gradient checkpointing: trade compute for memory
    if hasattr(model.causal_lm, "gradient_checkpointing_enable"):
        model.causal_lm.gradient_checkpointing_enable()

    # Detect transformer layer class for per-layer FSDP wrapping
    fsdp_plugin = None
    if distributed:
        try:
            # Find the decoder layers (works for Mistral, Qwen2, GPT-2, T5, etc.)
            inner = model.causal_lm.model if hasattr(model.causal_lm, "model") else None
            if inner is None:
                inner = model.causal_lm.transformer if hasattr(model.causal_lm, "transformer") else None
            if inner is None:
                inner = model.causal_lm

            if hasattr(inner, "layers"):
                layers = inner.layers
            elif hasattr(inner, "h"):
                layers = inner.h  # GPT-2 style
            elif hasattr(inner, "block"):
                layers = inner.block
            elif hasattr(inner, "encoder"):
                if hasattr(inner.encoder, "block"):
                    layers = inner.encoder.block  # T5 style
                else:
                    layers = [inner.encoder]
            elif hasattr(inner, "decoder"):
                if hasattr(inner.decoder, "layers"):
                    layers = inner.decoder.layers
                else:
                    layers = [inner.decoder]
            else:
                layers = [inner]

            layer_cls = type(layers[0]) if isinstance(layers, (list, torch.nn.ModuleList)) and len(layers) > 0 else type(layers)
            if is_main:
                print(f"[SummAct Stage 2] FSDP auto-wrap layer: {layer_cls.__name__}")

            fsdp_plugin = FullyShardedDataParallelPlugin(
                sharding_strategy=ShardingStrategy.FULL_SHARD,
                auto_wrap_policy=partial(
                    transformer_auto_wrap_policy,
                    transformer_layer_cls={layer_cls},
                ),
                state_dict_type=StateDictType.FULL_STATE_DICT,
                cpu_offload=CPUOffload(offload_params=False),
            )
        except Exception as e:
            if is_main:
                print(f"[SummAct Stage 2] Could not detect layer class: {e}, using default FSDP")

    # Initialize accelerator with FSDP config
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=1,
        fsdp_plugin=fsdp_plugin,
    )

    device = accelerator.device

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2)

    # Keep unwrapped reference (avoids accelerator.unwrap_model triggering broken deepspeed import)
    _raw_model = model

    # Prepare with accelerator (FSDP wraps here)
    model, optimizer, scheduler = accelerator.prepare(model, optimizer, scheduler)

    # Save directory
    model_tag = _compact_model_tag(args.model)
    comp_s = "_compHist" if args.compress_history else ""
    filter_s = f"_f_{args.ocr_filter_strategy}"
    if args.ocr_filter_strategy == "weighted":
        filter_s += f"_a{args.alpha}"
    note_s = f"_{args.note}" if args.note else ""

    save_dir = os.path.join(
        args.save_dir,
        f"SummAct_{model_tag}_{args.dataset}_h{args.max_history_steps}_k{args.top_k}"
        f"_ot{args.ocr_thresh}_bs{args.batch_size}_ep{args.epochs}"
        f"_aw{args.action_weight}{comp_s}{filter_s}{note_s}"
    )
    if accelerator.is_main_process:
        os.makedirs(save_dir, exist_ok=True)
        print(f"[SummAct Stage 2] Save dir: {save_dir}")

    best_ckpt = os.path.join(save_dir, "best_model.pth")
    if os.path.exists(best_ckpt) and not args.force_retrain:
        if accelerator.is_main_process:
            print(f"[SummAct Stage 2] Checkpoint exists, skipping training")
        return save_dir

    # Training loop
    log_file = os.path.join(save_dir, "training_loss.csv")
    if accelerator.is_main_process:
        with open(log_file, "w", newline="") as f:
            csv.writer(f).writerow(["Epoch", "Train_Loss", "Val_Loss", "Learning_Rate"])

    best_val_loss = float("inf")
    epochs_no_improve = 0
    batch_size = args.batch_size

    if accelerator.is_main_process:
        print(f"\n[SummAct Stage 2] Training {args.epochs} epochs...")
    for epoch in range(args.epochs):
        # Shuffle with same seed across all processes
        random.seed(args.seed + epoch)
        random.shuffle(train_ds)

        # --- Train ---
        model.train()
        total_train_loss = 0.0
        num_batches = (len(train_ds) + batch_size - 1) // batch_size

        for b in range(0, len(train_ds), batch_size):
            batch = train_ds[b:b + batch_size]
            queries = [item["data"][0] for item in batch]
            summaries = [item["data"][1] for item in batch]

            optimizer.zero_grad()
            loss = model(queries=queries, summaries=summaries)
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), args.clip_grad)
            optimizer.step()
            total_train_loss += float(loss.item())

        avg_train_loss = total_train_loss / max(1, num_batches)

        # --- Validate (all ranks participate for FSDP all-gather) ---
        model.eval()
        total_val_loss = 0.0
        num_val_batches = (len(val_ds) + batch_size - 1) // batch_size

        with torch.no_grad():
            for b in range(0, len(val_ds), batch_size):
                batch = val_ds[b:b + batch_size]
                queries = [item["data"][0] for item in batch]
                summaries = [item["data"][1] for item in batch]
                loss = model(queries=queries, summaries=summaries)
                total_val_loss += float(loss.item())

        avg_val_loss = total_val_loss / max(1, num_val_batches)

        # Spot check: gather full params (collective — all ranks must participate)
        unwrapped = _raw_model
        use_fsdp = accelerator.num_processes > 1

        sample = val_ds[:2]
        sample_queries = [item["data"][0] for item in sample]
        sample_summaries = [item["data"][1] for item in sample]

        if use_fsdp:
            # Gather ALL params (root FSDP + per-layer): embed_tokens & lm_head
            # are in the root FSDP unit, not per-layer units.
            with FSDP.summon_full_params(
                model, writeback=False, recurse=True
            ):
                if accelerator.is_main_process:
                    preds = unwrapped.generate_intents(sample_queries)
                else:
                    preds = None
        else:
            if accelerator.is_main_process:
                preds = unwrapped.generate_intents(sample_queries)
            else:
                preds = None

        # Gather train loss from all processes (collective)
        avg_train_loss_tensor = torch.tensor([avg_train_loss], device=device)
        if accelerator.num_processes > 1:
            avg_train_losses = accelerator.gather_for_metrics(avg_train_loss_tensor)
            avg_train_loss = avg_train_losses.mean().item()

        if accelerator.is_main_process:
            if preds is not None:
                print(f"\n{'='*50}")
                print(f"[SummAct] Epoch {epoch+1} spot check:")
                for i in range(len(preds)):
                    print(f"[Gold]: {sample_summaries[i]}")
                    print(f"[Pred]: {preds[i]}")
                print(f"{'='*50}")

            scheduler.step(avg_val_loss)
            current_lr = optimizer.param_groups[0]["lr"]

            print(f"[SummAct] Epoch {epoch+1} | Train: {avg_train_loss:.4f} | "
                  f"Val: {avg_val_loss:.4f} | LR: {current_lr:.2e}")

            with open(log_file, "a", newline="") as f:
                csv.writer(f).writerow([epoch + 1, avg_train_loss, avg_val_loss, current_lr])

        # Update best loss on main process
        if accelerator.is_main_process:
            is_better = avg_val_loss < best_val_loss
            if is_better:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
        else:
            is_better = False

        # Sync save flag to all ranks (collective)
        save_flag = torch.tensor([1 if is_better else 0], device=device)
        if accelerator.num_processes > 1:
            torch.distributed.all_reduce(save_flag, op=torch.distributed.ReduceOp.MAX)

        if save_flag.item() > 0:
            accelerator.wait_for_everyone()
            state_dict = accelerator.get_state_dict(model)
            if accelerator.is_main_process:
                torch.save(state_dict, best_ckpt)
                print(f"[SummAct] Best model (val_loss={best_val_loss:.4f})")

        # Sync early-stop counter to all ranks
        no_improve_tensor = torch.tensor([epochs_no_improve], device=device)
        if accelerator.num_processes > 1:
            torch.distributed.all_reduce(no_improve_tensor, op=torch.distributed.ReduceOp.MAX)
            epochs_no_improve = int(no_improve_tensor.item())

        if args.patience > 0 and epochs_no_improve >= args.patience:
            if accelerator.is_main_process:
                print(f"[SummAct] Early stop at epoch {epoch+1}")
            break

    accelerator.wait_for_everyone()
    elapsed = time.time() - start_time
    if accelerator.is_main_process:
        print(f"[SummAct Stage 2] Training done in {elapsed:.1f}s, best val: {best_val_loss:.4f}")
    return save_dir


# ============================================================
# Inference
# ============================================================

def inference(args, save_dir):
    """Generate intent predictions using the fine-tuned model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(save_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print(f"[SummAct] No checkpoint: {ckpt_path}")
        return None

    # Test data
    prompt_file = os.path.join(os.path.dirname(__file__), "prompts", "intent_summarisation_prompt.txt")
    steps_dir = args.steps_dir or os.path.join(
        os.path.dirname(__file__), "data", "steps", args.dataset, "test")

    if args.dataset == "android_control":
        test_data = args.test_data or "/data/zhanyirui/gui/Android-Control/test"
        test_ocr = args.test_ocr or "/data/zhanyirui/gui/Android-Control_ocr_results/test"
    else:
        test_data = args.test_data or "/data/zhanyirui/gui/android_in_the_zoo/test"
        test_ocr = args.test_ocr or "/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test"

    print(f"[SummAct] Test data: {test_data}")
    print(f"[SummAct] Steps dir: {steps_dir}")

    test_dataset = SummActPromptDataset(
        prompt_file=prompt_file,
        original_root=test_data,
        ocr_root=test_ocr,
        steps_json_dir=steps_dir,
        max_history_steps=args.max_history_steps,
        top_k=args.top_k,
        ocr_thresh=args.ocr_thresh,
        compress_history=args.compress_history,
        dataset_mode=args.dataset,
        ocr_filter_strategy=args.ocr_filter_strategy,
        alpha=args.alpha,
        max_samples=args.test_sample if args.test_sample > 0 else None,
    )
    print(f"[SummAct] Test samples: {len(test_dataset)}")

    model = SummActModel(
        model_name_or_path=args.model,
        max_seq_length=args.max_seq_length,
        max_target_length=args.max_target_length,
        action_weight=args.action_weight,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
    model.to(device)
    model.eval()

    predictions = []
    batch_size = args.batch_size

    with torch.no_grad():
        for b in range(0, len(test_dataset), batch_size):
            batch = test_dataset[b:b + batch_size]
            queries = [item["data"][0] for item in batch]
            summaries = [item["data"][1] for item in batch]

            preds = model.generate_intents(
                queries,
                num_beams=args.eval_num_beams if args.eval_decode == "beam" else 1,
                do_sample=args.eval_decode == "sample",
                temperature=args.eval_temperature,
                top_p=args.eval_top_p,
            )

            for gold, pred in zip(summaries, preds):
                # Strip [SUMMARY] prefix if present
                gold_clean = gold.replace("[SUMMARY] ", "").strip()
                pred_clean = pred.replace("[SUMMARY] ", "").strip()
                predictions.append({"gold": gold_clean, "pred": pred_clean})

    pred_path = os.path.join(save_dir, "predictions.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)
    print(f"[SummAct] Predictions: {pred_path} ({len(predictions)} samples)")

    del model
    torch.cuda.empty_cache()
    return pred_path


# ============================================================
# Evaluation (BiFact)
# ============================================================

def evaluate(args, save_dir, pred_path):
    """Run BiFact evaluation."""
    if pred_path is None:
        return
    print(f"\n[SummAct] BiFact evaluation...")

    bifact_path = os.path.join(os.path.dirname(__file__), "..", "bifact_evaluator.py")
    if not os.path.exists(bifact_path):
        print("[SummAct] bifact_evaluator.py not found, skipping")
        return

    import importlib.util
    spec = importlib.util.spec_from_file_location("bifact_evaluator", bifact_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    BifactEvaluator = mod.BifactEvaluator

    evaluator = BifactEvaluator(
        model_name=args.eval_model,
        base_url=args.eval_base_url,
        api_key=args.eval_api_key,
    )
    results = evaluator.evaluate_file(pred_path)
    results_path = os.path.join(save_dir, "bifact_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[SummAct] BiFact results: {results_path}")

    if results:
        f1s = [r.get("f1", 0) for r in results]
        ps = [r.get("precision", 0) for r in results]
        rs = [r.get("recall", 0) for r in results]
        print(f"[SummAct] BiFact — P: {sum(ps)/max(1,len(ps)):.4f}, "
              f"R: {sum(rs)/max(1,len(rs)):.4f}, F1: {sum(f1s)/max(1,len(f1s)):.4f}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="SummAct: GUI Intent Prediction (Strict Reproduction)")

    # Data
    parser.add_argument("--dataset", type=str, default="aitz", choices=["aitz", "android_control"])
    parser.add_argument("--ocr_root", type=str, default=None)
    parser.add_argument("--test_data", type=str, default=None)
    parser.add_argument("--test_ocr", type=str, default=None)
    parser.add_argument("--steps_dir", type=str, default=None,
                        help="Directory with pre-generated steps JSON")
    parser.add_argument("--steps_model", type=str, default=None,
                        help="Model for step generation (defaults to --model)")

    # Model
    parser.add_argument("--model", type=str, default="/data/zhanyirui/LLM/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--max_target_length", type=int, default=128)
    parser.add_argument("--action_weight", type=float, default=2.0,
                        help="Weight multiplier for action-related tokens in loss")

    # Training
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--force_retrain", action="store_true")
    parser.add_argument("--note", type=str, default="")

    # Dataset params
    parser.add_argument("--max_history_steps", type=int, default=5)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--ocr_thresh", type=float, default=0.8)
    parser.add_argument("--compress_history", action="store_true")
    parser.add_argument("--ocr_filter_strategy", type=str, default="anchor",
                        choices=["anchor", "random", "top_down", "weighted", "none"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--subset", type=int, default=-1)
    parser.add_argument("--train_sample", type=int, default=-1)
    parser.add_argument("--test_sample", type=int, default=-1)

    # Pipeline control
    parser.add_argument("--skip_step_gen", action="store_true",
                        help="Skip Stage 1 (sub-intention generation)")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_inference", action="store_true")
    parser.add_argument("--skip_eval", action="store_true")
    parser.add_argument("--only_inference", action="store_true")
    parser.add_argument("--checkpoint_dir", type=str, default=None)

    # Inference
    parser.add_argument("--eval_decode", type=str, default="greedy",
                        choices=["beam", "greedy", "sample"])
    parser.add_argument("--eval_num_beams", type=int, default=4)
    parser.add_argument("--eval_temperature", type=float, default=0.7)
    parser.add_argument("--eval_top_p", type=float, default=0.9)

    # Evaluation
    parser.add_argument("--eval_model", type=str, default="gpt-4o")
    parser.add_argument("--eval_base_url", type=str, default=None)
    parser.add_argument("--eval_api_key", type=str, default=None)

    args = parser.parse_args()

    # If launched with accelerate/torchrun, init distributed early for stage sync
    local_rank = os.environ.get("LOCAL_RANK", None)
    if local_rank is not None:
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(int(local_rank))

    if args.only_inference:
        if not _is_main_process():
            return
        if args.checkpoint_dir is None:
            print("[SummAct] --only_inference requires --checkpoint_dir")
            return
        save_dir = args.checkpoint_dir
        pred_path = inference(args, save_dir)
        if not args.skip_eval:
            evaluate(args, save_dir, pred_path)
    else:
        # Stage 1: Generate sub-intentions (main process only)
        if not args.skip_step_gen and _is_main_process():
            run_step_generation(args)

        # Sync: wait for main process to finish generating steps files
        if not args.skip_step_gen and torch.distributed.is_initialized():
            torch.distributed.barrier()

        # Stage 2: Train (multi-GPU via FSDP)
        if not args.skip_train:
            save_dir = train(args)
        else:
            save_dir = args.checkpoint_dir

        # Inference (main process only)
        if not args.skip_inference and save_dir and _is_main_process():
            pred_path = inference(args, save_dir)
            if not args.skip_eval:
                evaluate(args, save_dir, pred_path)


if __name__ == "__main__":
    main()
