import os
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'

import csv
import json
import random
import time
import argparse
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from transformers import T5ForConditionalGeneration, T5Tokenizer
from tqdm import tqdm
from codecarbon import EmissionsTracker

# ==========================================
# 1. 导入纯文本 Dataset
# ==========================================
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset, text_collate_fn

# ==========================================
# 2. 纯文本大模型封装类
# ==========================================
class Text2IntentModel(nn.Module):
    def __init__(self, model_name="t5-base", max_source_length=1024, max_target_length=64):
    # def __init__(self, model_name="t5-small", max_source_length=512, max_target_length=64):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)

        self.tokenizer.truncation_side = 'left'

        self.seq2seq = T5ForConditionalGeneration.from_pretrained(model_name)

        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    def forward(self, input_texts, target_texts=None):
        """
        前向传播计算 Loss，或生成文本
        """
        # 1. 编码输入文本 (截断防爆显存)
        inputs = self.tokenizer(
            input_texts,
            padding=True,
            truncation=True,
            # truncation_side='left',  # 🌟 强制要求：如果超长，切掉最上面的老旧历史，死保最下面的最新动作！
            max_length=self.max_source_length,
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

            outputs = self.seq2seq(**inputs, labels=labels)
            return outputs.loss

        else:
            # 推理模式：生成意图
            generated_ids = self.seq2seq.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_length=self.max_target_length,
                num_beams=4,                 # 集束搜索
                early_stopping=True,
                no_repeat_ngram_size=2,
                length_penalty=1.0
            )
            return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


def generate_predictions(model, input_texts, decode_mode, eval_do_sample, eval_num_beams, eval_temperature, eval_top_p):
    """
    与 evaluate 脚本的解码协议对齐：
    - beam: beam search
    - greedy: greedy decoding
    - sample: nucleus sampling
    """
    inputs = model.tokenizer(
        input_texts,
        padding=True,
        truncation=True,
        max_length=model.max_source_length,
        return_tensors="pt",
    ).to(model.device)

    if decode_mode == "beam":
        generated_ids = model.seq2seq.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_length=model.max_target_length,
            num_beams=eval_num_beams,
            early_stopping=True,
            no_repeat_ngram_size=2,
            length_penalty=1.0,
        )
    elif decode_mode == "greedy":
        generated_ids = model.seq2seq.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_length=model.max_target_length,
            num_beams=1,
            do_sample=False,
        )
    elif decode_mode == "sample":
        generated_ids = model.seq2seq.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_length=model.max_target_length,
            do_sample=eval_do_sample,
            temperature=eval_temperature,
            top_p=eval_top_p,
        )
    else:
        raise ValueError(f"未知 eval_decode: {decode_mode}")

    return model.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)


def inference(save_dir, model_name, test_data_path, test_ocr_path, ocr_thresh,
              max_history_steps, top_k, compress_history, batch_size,
              eval_decode, eval_num_beams, eval_temperature, eval_top_p, eval_do_sample,
              dataset_mode="aitz", test_sample=-1, ocr_filter_strategy="anchor", alpha=0.5,
              ablation_no_order_no_action=False):
    """训练完成后，加载最佳模型进行推理，保存预测结果到 predictions.json"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = os.path.join(save_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print(f"❌ 找不到最佳模型: {ckpt_path}，跳过推理")
        return

    print(f"\n🚀 开始推理阶段...")
    print(f"📂 测试集原数据: {test_data_path}")
    print(f"📂 测试集OCR数据: {test_ocr_path}")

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
    )

    # 随机子采样（用于 Android-Control 等大数据集，保证与 run.py baseline 一致）
    if test_sample > 0 and test_sample < len(test_dataset):
        random.seed(42)
        sampled_indices = random.sample(range(len(test_dataset)), test_sample)
        sampled_indices.sort()
        test_dataset = Subset(test_dataset, sampled_indices)
        print(f"🎲 测试集随机采样 {test_sample} 条数据 (seed=42), 与 baseline 一致")

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=text_collate_fn)
    print(f"📦 测试集样本数: {len(test_dataset)}")

    model = Text2IntentModel(model_name=model_name)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    predictions = []
    current_idx = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Model Inference"):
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

            for gold, pred in zip(gold_intents, predicted_intents):
                current_idx += 1
                predictions.append({
                    "sample_idx": current_idx,
                    "gold": gold.strip(),
                    "pred": pred.strip(),
                })

    predictions_path = os.path.join(save_dir, "predictions.json")
    with open(predictions_path, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, ensure_ascii=False, indent=2)

    print(f"✅ 推理完成！共 {len(predictions)} 条预测，保存至: {predictions_path}")

    del model, test_loader, test_dataset
    torch.cuda.empty_cache()
    print("🗑️ 已释放模型与数据集的 GPU 显存")


# ==========================================
# 3. 训练主循环
# ==========================================
def train(ocr_root, epochs, note, subset_size, patience, batch_size, model_name, ocr_thresh, max_history_steps, top_k, compress_history, seed, dataset_mode="aitz", train_sample=-1, ocr_filter_strategy="anchor", alpha=0.5, ablation_no_order_no_action=False, ckpt_base="./checkpoints"):
    start_time = time.time()

    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️ 使用设备: {device}")
    print(f"📝 实验备注: {note} (纯文本大模型直出方案)")
    print(f"🔄 计划总轮数: {epochs}, Batch Size: {batch_size}")
    print(f"📦 数据集模式: {dataset_mode}")

    # 根据 dataset_mode 选择对应的数据路径
    if dataset_mode == "android_control":
        data_path = "/data/zhanyirui/gui/Android-Control/train"
    else:
        data_path = "/data/zhanyirui/gui/android_in_the_zoo/train"

    # 实例化纯文本 Dataset
    full_dataset = OCRTextGUITrajectoryDataset(
        original_root=data_path, ocr_root=ocr_root, ocr_thresh=ocr_thresh,
        max_history_steps=max_history_steps, top_k=top_k, compress_history=compress_history,
        dataset_mode=dataset_mode, ocr_filter_strategy=ocr_filter_strategy, alpha=alpha,
        ablation_no_order_no_action=ablation_no_order_no_action,
    )

    # 随机子采样（用于 Android-Control 等大数据集，保证与 run.py baseline 一致）
    if train_sample > 0 and train_sample < len(full_dataset):
        random.seed(42)
        sampled_indices = random.sample(range(len(full_dataset)), train_sample)
        sampled_indices.sort()  # 保持原始顺序
        full_dataset = Subset(full_dataset, sampled_indices)
        print(f"🎲 随机采样 {train_sample} 条数据 (seed=42), 与 baseline 一致")

    if subset_size > 0:
        actual_size = min(subset_size, len(full_dataset))
        full_dataset = Subset(full_dataset, range(actual_size))
        print(f"⚠️ 【快速测试模式开启】仅使用前 {actual_size} 条数据！")

    total_size = len(full_dataset)
    val_size = max(1, int(0.1 * total_size))
    train_size = total_size - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size],
                                               generator=torch.Generator().manual_seed(seed))

    print(f"📦 数据集划分完毕：训练集 {train_size} 条，验证集 {val_size} 条")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=text_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=text_collate_fn)

    # 初始化模型 (纯文本方案不再需要 SBERT)
    print(f"📦 正在初始化 {model_name} 模型...")
    model = Text2IntentModel(model_name=model_name).to(device)

    # 纯语言模型微调，学习率可以稍微大一点
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    note_suffix = f"_{note}" if note else ""
    comp_suffix = "_compHist" if compress_history else ""
    filter_suffix = f"_f_{ocr_filter_strategy}"
    if ocr_filter_strategy == "weighted":
        filter_suffix += f"_a{alpha}"
    ablation_suffix = "_abl_no_reorder_no_action" if ablation_no_order_no_action else ""
    model_tag = os.path.basename(model_name.rstrip("/"))
    save_dir = f"{ckpt_base}/{model_tag}_hist{max_history_steps}_topk{top_k}_ot{ocr_thresh}_bs{batch_size}_ep{epochs}{comp_suffix}{filter_suffix}{note_suffix}{ablation_suffix}"
    os.makedirs(save_dir, exist_ok=True)

    best_ckpt_path = os.path.join(save_dir, "best_model.pth")
    if os.path.exists(best_ckpt_path):
        print(f"✅ 已存在训练好的模型: {best_ckpt_path}，跳过训练")
        return save_dir

    log_file = os.path.join(save_dir, "training_loss.csv")
    with open(log_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train_Loss", "Val_Loss", "Learning_Rate"])

    best_val_loss = float('inf')
    history_train_loss = []
    history_val_loss = []
    epochs_no_improve = 0

    print("\n🚀 开始纯文本序列端到端微调...")
    for epoch in tqdm(range(epochs), desc=f"🚀 总体进度 [{note}]", position=0):
        # ---------------- 训练阶段 ----------------
        model.train()
        total_train_loss = 0

        train_bar = tqdm(train_loader, desc=f"Train Epoch {epoch+1}/{epochs}", position=1, leave=False)
        for batch in train_bar:
            inputs = batch["inputs"]
            targets = batch["targets"]

            if not inputs: continue

            optimizer.zero_grad()
            loss = model(input_texts=inputs, target_texts=targets)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            train_bar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_train_loss = total_train_loss / len(train_loader)

        # ---------------- 验证阶段 ----------------
        model.eval()
        total_val_loss = 0
        val_bar = tqdm(val_loader, desc=f"Valid Epoch {epoch+1}/{epochs}", position=1, leave=False)
        sample_printed = False

        with torch.no_grad():
            for batch in val_bar:
                inputs = batch["inputs"]
                targets = batch["targets"]
                if not inputs: continue

                loss = model(input_texts=inputs, target_texts=targets)
                total_val_loss += loss.item()

                # 抽查验证效果
                if not sample_printed:
                    generated_texts = model(input_texts=inputs)
                    tqdm.write("\n" + "="*50)
                    tqdm.write(f"🔍 Text-T5 | Epoch {epoch+1} 效果抽查:")
                    for idx in range(min(2, len(generated_texts))):
                        tqdm.write(f"【真实意图】: {targets[idx]}")
                        tqdm.write(f"【模型生成】: {generated_texts[idx]}")
                    tqdm.write("="*50 + "\n")
                    sample_printed = True

        avg_val_loss = total_val_loss / len(val_loader)

        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        tqdm.write(f"✅ Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr}")

        with open(log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, avg_train_loss, avg_val_loss, current_lr])

        history_train_loss.append(avg_train_loss)
        history_val_loss.append(avg_val_loss)

        # 保存逻辑
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0
            best_ckpt_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), best_ckpt_path)
            tqdm.write(f"🏆 发现更低的 Val Loss ({best_val_loss:.4f})，已保存！")
        else:
            epochs_no_improve += 1
            tqdm.write(f"⚠️ Val Loss 未下降 (连续 {epochs_no_improve} 轮)")

        if epochs_no_improve >= patience:
            tqdm.write(f"🛑 验证集 Loss 连续 {patience} 轮未下降，Early Stopping！")
            break

    # ================= 结尾画图部分 =================
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(history_train_loss) + 1), history_train_loss, marker='.', color='b', label='Train Loss')
    plt.plot(range(1, len(history_val_loss) + 1), history_val_loss, marker='.', color='r', label='Val Loss')
    plt.title(f'{model_name} Fine-tuning (hist{max_history_steps}_topk{top_k}_ot{ocr_thresh})', fontsize=14)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    plot_path = os.path.join(save_dir, "loss_curve.png")
    plt.savefig(plot_path, bbox_inches='tight', dpi=300)
    print(f"\n🎉 训练结束！图表保存在: {plot_path}")

    return save_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Text-T5 GUI Intent Prediction")
    parser.add_argument("--ocr_root", type=str, default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/train")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--note", type=str, default="only_ocr")
    parser.add_argument("--subset", type=int, default=-1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8) # 纯文本方案显存占用很小，Batch 可以开大
    parser.add_argument("--model", type=str, default="t5-small", help="t5-small, t5-base, 或 bart-base")
    parser.add_argument("--ocr_thresh", type=float, default=0.9)
    parser.add_argument("--max_history_steps", type=int, default=3, help="Number of previous screen steps to include")
    parser.add_argument("--top_k", type=int, default=15, help="Number of UI elements near action point to keep")
    parser.add_argument("--compress_history", action="store_true", help="Remove SCROLL steps from history")
    parser.add_argument("--seed", type=int, default=42)
    # 推理相关参数
    parser.add_argument("--skip_inference", action="store_true", help="跳过训练后的推理阶段")
    parser.add_argument("--only_inference", action="store_true", help="仅推理模式：跳过训练，加载已有 checkpoint 进行推理并测量能耗")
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
    parser.add_argument("--dataset", type=str, default="aitz", choices=["aitz", "android_control"],
                        help="Dataset mode: aitz (default) or android_control")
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

    args = parser.parse_args()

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

        # CodeCarbon 追踪：仅包裹推理阶段
        tracker = EmissionsTracker(
            project_name="T5_Inference_Carbon",
            output_dir=save_dir,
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
        )

        emissions_raw: float = tracker.stop()
        emissions_csv = os.path.join(save_dir, "emissions.csv")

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

        predictions_path = os.path.join(save_dir, "predictions.json")
        num_inferences = 0
        if os.path.exists(predictions_path):
            with open(predictions_path, 'r') as f:
                preds = json.load(f)
            num_inferences = len(preds)
            co2_per_1k = emissions_corrected * 1000 / num_inferences * 1000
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
        summary_path = os.path.join(save_dir, "emissions_summary.json")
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
                ablation_no_order_no_action=args.ablation_no_order_no_action,
            )
