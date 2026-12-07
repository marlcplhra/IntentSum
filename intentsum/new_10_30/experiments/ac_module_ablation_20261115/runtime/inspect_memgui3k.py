"""Export MemGUI-3K screenshots, actual OCR inputs, labels, and saved predictions."""

import argparse
import base64
import html
import json
import random
from pathlib import Path

from transformers import T5Tokenizer

from memgui3k_data import image_path, read_episode
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset


def main() -> None:
    """Write a self-contained HTML inspection page and full JSON/text examples."""
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=project / "datasets/memgui3k")
    parser.add_argument("--ocr_root", type=Path, default=None)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--predictions_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--model", default=str(project.parent.parent / "LLM/flan-t5-base"))
    parser.add_argument("--max_history_steps", type=int, default=7)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--ocr_thresh", type=float, default=0.8)
    parser.add_argument("--max_source_length", type=int, default=1024)
    parser.add_argument("--keep_debug_overlay", action="store_true",
                        help="Reproduce the legacy pointer-strip OCR inputs")
    parser.add_argument('--context_mode',
                        choices=['legacy', 'evidence', 'evidence_v2', 'evidence_v3'],
                        default=None,
                        help='Defaults to the saved prediction config, or legacy')
    args = parser.parse_args()
    if args.num_samples < 1 or args.max_source_length < 1:
        parser.error("Sample count and source token limit must be positive")
    manifest = json.loads((args.data_root / "manifest.json").read_text(encoding="utf-8"))
    memberships = {r["episode_id"]: split for split, rows in manifest["splits"].items() for r in rows}
    predictions = {}
    remove_debug_overlay = not args.keep_debug_overlay
    context_mode = args.context_mode or 'legacy'
    if args.predictions_path:
        saved_config_path = args.predictions_path.parent / 'inference_config.json'
        if saved_config_path.is_file():
            saved_config = json.loads(saved_config_path.read_text(encoding='utf-8'))
            remove_debug_overlay = saved_config.get('remove_debug_overlay', False)
            saved_mode = saved_config.get('context_mode', 'legacy')
            if args.context_mode is not None and args.context_mode != saved_mode:
                parser.error('Context mode differs from saved prediction inputs')
            context_mode = saved_mode
            if args.keep_debug_overlay and remove_debug_overlay:
                parser.error('Saved predictions used debug filtering; --keep_debug_overlay would reconstruct different inputs')
        for prediction in json.loads(args.predictions_path.read_text(encoding="utf-8")):
            predictions[Path(prediction["traj_path"]).resolve()] = prediction
    tokenizer = T5Tokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.truncation_side = "left"
    tokenizer.model_max_length = args.max_source_length
    dataset = OCRTextGUITrajectoryDataset(
        args.data_root / args.split, args.ocr_root or args.data_root / "ocr",
        dataset_mode="memgui3k", max_history_steps=args.max_history_steps,
        top_k=args.top_k, ocr_thresh=args.ocr_thresh,
        ocr_filter_strategy="weighted", alpha=0.5,
        remove_debug_overlay=remove_debug_overlay,
        context_mode=context_mode, context_token_budget=args.max_source_length,
        context_tokenizer=tokenizer if context_mode in {'evidence', 'evidence_v2', 'evidence_v3'} else None,
    )
    samples = dataset.trajectories
    if args.num_samples < len(samples):
        samples = random.Random(args.seed).sample(samples, args.num_samples)
    records, cards, text_blocks = [], [], []
    for number, sample in enumerate(samples, 1):
        episode = Path(sample["traj_path"])
        steps, label, image_root = read_episode(episode)
        raw_tokens = tokenizer(sample["input_prompt"], truncation=False)["input_ids"]
        effective_tokens = tokenizer(
            sample["input_prompt"], truncation=True, max_length=args.max_source_length,
        )["input_ids"]
        saved_prediction = predictions.get(episode.resolve())
        if saved_prediction and saved_prediction["gold"] != sample["target_intent"]:
            raise ValueError(f"Saved prediction has a different gold label: {episode}")
        prediction = saved_prediction["pred"] if saved_prediction else None
        compression = sample.get('context_compression')
        selected_steps = {p['source_step'] for p in compression['selected_pages']} if compression else None
        displayed_steps = [step for step in steps if step['step'] in selected_steps] if selected_steps is not None else steps[-args.max_history_steps:]
        screens = [{"source_step": step["step"], "action": step["action"],
                    "path": str(image_path(image_root, step["screenshot"]))}
                   for step in displayed_steps]
        record = {
            "number": number, "episode_id": episode.name,
            "prepared_split": memberships[episode.name], "official_split": label["source_split"],
            "cleaned_trajectory_steps": len(steps), "retained_screens": len(screens),
            "input_tokens_before_truncation": len(raw_tokens),
            "input_tokens_after_truncation": len(effective_tokens),
            "remove_debug_overlay": remove_debug_overlay,
            'context_mode': context_mode, 'context_compression': compression,
            "model_input": sample["input_prompt"],
            "decoded_effective_model_input": tokenizer.decode(effective_tokens, skip_special_tokens=True),
            "gold_task_description": sample["target_intent"], "model_prediction": prediction,
            "screenshots": screens,
        }
        records.append(record)
        text = (
            f"[{number}] {episode.name} ({record['prepared_split']})\n"
            f"清洗后长度：{len(steps)}；保留截图：{len(screens)}；"
            f"输入 token：{len(raw_tokens)} -> {len(effective_tokens)}\n\n"
            f"模型输入：\n{sample['input_prompt']}\n\n"
            f"真实标签：\n{sample['target_intent']}\n\n"
            f"实际预测：\n{prediction if prediction is not None else '（未提供预测文件）'}\n"
        )
        text_blocks.append(text)
        print(text)
        images = []
        for screen in screens:
            data = base64.b64encode(Path(screen["path"]).read_bytes()).decode("ascii")
            images.append(
                f'<figure><figcaption>原始第 {screen["source_step"]} 步 · '
                f'{html.escape(screen["action"]["action_type"])}</figcaption>'
                f'<img src="data:image/png;base64,{data}" alt="Step {screen["source_step"]}" '
                'onclick="document.getElementById(\'full-image\').src=this.src;'
                'document.getElementById(\'image-dialog\').showModal()"></figure>'
            )
        cards.append(
            f'<section><h2>[{number}] {html.escape(episode.name)}</h2>'
            f'<p>划分：{record["prepared_split"]}；清洗后 {len(steps)} 步；'
            f'模型选择 {len(screens)} 个观察节点；编码后输入 {len(effective_tokens)} token。</p>'
            f'<div class="screens">{"".join(images)}</div>'
            f'<h3>真实任务标签</h3><pre>{html.escape(sample["target_intent"])}</pre>'
            f'<h3>实际模型预测</h3><pre>{html.escape(prediction or "（未提供预测文件）")}</pre>'
            f'<details><summary>查看完整 OCR + 动作输入</summary>'
            f'<pre>{html.escape(sample["input_prompt"])}</pre></details></section>'
        )
    output = args.output_dir or args.data_root / "examples"
    output.mkdir(parents=True, exist_ok=True)
    (output / "examples.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "examples.txt").write_text("\n".join(text_blocks), encoding="utf-8")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>MemGUI-3K 输入输出样例</title><style>
body{font-family:system-ui,sans-serif;max-width:1400px;margin:32px auto;padding:0 20px;color:#222;background:#f5f7fa}
section{background:white;border:1px solid #ddd;border-radius:8px;padding:20px;margin:24px 0}
h2{font-size:19px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f4f7;padding:14px;line-height:1.5}
.screens{display:flex;gap:12px;overflow-x:auto}figure{margin:0;flex:0 0 145px}figcaption{font-size:12px;margin-bottom:8px}
figure img{width:145px;cursor:zoom-in}summary{cursor:pointer;padding:12px 0}dialog{max-width:90vw;max-height:90vh}
dialog img{max-width:80vw;max-height:80vh}button{padding:8px 16px}
</style><h1>MemGUI-3K 输入输出样例</h1>
<p>原始截图 → OCR + 执行动作 → 文本模型 → 意图描述。点击截图可放大；完整输入在每条样例下方展开。</p>
<p>预测读取自传入的 predictions.json；真实标签与实际预测分别展示。训练、验证、测试样例的划分逐条标明。</p>
""" + "".join(cards) + """<dialog id="image-dialog"><button onclick="this.parentElement.close()">关闭</button><br>
<img id="full-image" alt="完整截图"></dialog></html>"""
    (output / "examples.html").write_text(page, encoding="utf-8")
    print(f"\n已保存：{output.resolve()}")


if __name__ == "__main__":
    main()
