"""Export exact T5 inputs, complete provenance, and an offline sample viewer."""

import argparse
import base64
import html
import io
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image
from transformers import T5Tokenizer

from action_delta_context import Settings, compress_trajectory, configuration
from action_delta_data import load_action_delta
from evidence_data import discover_evidence_episodes


def main():
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['memgui3k', 'aitz', 'android_control'])
    parser.add_argument('--data_root', type=Path, required=True)
    parser.add_argument('--ocr_root', type=Path, required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--episodes', nargs='*', help='Explicit episode directory names')
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--model', default=str(project.parent / 'LLM/flan-t5-base'))
    parser.add_argument('--token_budget', type=int, default=2048)
    parser.add_argument('--ocr_thresh', type=float, default=0.8)
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('--count must be positive')
    episodes = discover_evidence_episodes(args.data_root / args.split, args.dataset)
    if args.episodes:
        lookup = {p.name: p for p in episodes}
        missing = set(args.episodes) - lookup.keys()
        if missing:
            parser.error(f'Episodes not found: {sorted(missing)}')
        episodes = [lookup[name] for name in args.episodes]
    else:
        # Spread examples across the split, with stable selection and no labels.
        n = min(args.count, len(episodes))
        episodes = [episodes[round(i * (len(episodes) - 1) / max(1, n - 1))] for i in range(n)]
    tokenizer = T5Tokenizer.from_pretrained(args.model, local_files_only=True)
    settings = Settings.from_env()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ocr_root = args.ocr_root if args.dataset == 'memgui3k' else args.ocr_root / args.split
    cases, articles = [], []
    for episode in episodes:
        observations, actions, label = load_action_delta(episode, ocr_root, args.dataset, args.ocr_thresh)
        result = compress_trajectory(observations, actions,
                                    lambda s: len(tokenizer.encode(s, add_special_tokens=True, verbose=False)),
                                    args.token_budget, settings)
        case_dir = args.output_dir / episode.name
        case_dir.mkdir(exist_ok=True)
        (case_dir / 'model_input.txt').write_text(result['input_prompt'] + '\n', encoding='utf-8')
        (case_dir / 'case.json').write_text(json.dumps(dict(
            dataset=args.dataset, split=args.split, episode=str(episode.resolve()),
            ocr_root=str(ocr_root.resolve()), gold_for_reference=label['goal'],
            compression=result,
        ), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        selected = {(source['observation_id'], source['cell_id'])
                    for fact in result['facts'] if fact['status'] == 'selected'
                    for source in fact['sources'] + fact['context']}
        images = []
        for observation in observations:
            with Image.open(observation.image_path) as raw:
                thumbnail = raw.convert('RGB')
                thumbnail.thumbnail((300, 620))
                buffer = io.BytesIO()
                thumbnail.save(buffer, 'JPEG', quality=75)
            encoded = base64.b64encode(buffer.getvalue()).decode('ascii')
            cells = ''.join(
                f'<tr><td>{cell.id}</td><td>{html.escape(cell.text)}</td>'
                f'<td>{"保留" if (observation.id, cell.id) in selected else "未选"}</td></tr>'
                for cell in observation.cells)
            action = next((a for a in actions if a.before_obs_id == observation.id), None)
            caption = f'{observation.id} / step {observation.source_step} / {action.action_type if action else "final"}'
            images.append(f'<figure><figcaption>{html.escape(caption)}</figcaption>'
                          f'<img loading="lazy" src="data:image/jpeg;base64,{encoded}" alt="{html.escape(caption)}">'
                          f'<details><summary>清理后的 OCR 与入选情况</summary><table>{cells}</table></details></figure>')
        fact_rows = ''.join(
            f'<tr><td>{f["section"]}</td><td>{f["kind"]}</td>'
            f'<td>{html.escape(" → ".join(s["text"] for s in f["sources"]))}</td>'
            f'<td>{f["status"]}</td></tr>' for f in result['facts'])
        summary = dict(episode=episode.name, dataset=args.dataset, stats=result['stats'],
                       input_path=f'{episode.name}/model_input.txt', metadata_path=f'{episode.name}/case.json')
        cases.append(summary)
        articles.append(
            f'<article id="{html.escape(episode.name)}"><h2>{html.escape(episode.name)}</h2>'
            f'<p class="gold">参考标签（不进入模型输入）：{html.escape(label["goal"])}</p>'
            f'<p>{len(observations)} 张截图；输入 {result["stats"]["input_tokens"]} tokens；'
            f'未知转移 {result["stats"]["unknown_transitions"]}；字号过滤 {result["stats"]["font_filtered_facts"]} 条记录。</p>'
            f'<p><a href="{episode.name}/model_input.txt">完整模型输入 TXT</a> · '
            f'<a href="{episode.name}/case.json">完整处理记录 JSON</a></p>'
            f'<h3>实际送给 T5 的输入</h3><pre>{html.escape(result["input_prompt"])}</pre>'
            f'<details><summary>各条增删改及过滤状态</summary><table><thead><tr><th>事件</th><th>类型</th><th>文字</th><th>状态</th></tr></thead>'
            f'<tbody>{fact_rows}</tbody></table></details><h3>原始截图</h3><div class="frames">'
            + ''.join(images) + '</div></article>')
        print(f'{args.dataset}/{episode.name}: {result["stats"]["input_tokens"]} tokens -> {case_dir / "model_input.txt"}')
    manifest = dict(dataset=args.dataset, split=args.split, options=asdict(settings), configuration=configuration(),
                    tokenizer=str(Path(args.model).resolve()), token_budget=args.token_budget, cases=cases)
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    nav = ' · '.join(f'<a href="#{html.escape(c["episode"])}">{html.escape(c["episode"])}</a>' for c in cases)
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Action delta 模型输入样例</title><style>
body{font:16px/1.6 system-ui,sans-serif;max-width:1300px;margin:30px auto;padding:0 20px;color:#182333;background:#f4f6fa}
article{margin:30px 0;padding:24px;background:white;border-radius:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#101a2a;color:#e1ebfa;padding:20px;font:14px/1.6 monospace}
.frames{display:flex;gap:16px;overflow:auto;align-items:start}figure{margin:0;min-width:260px;max-width:300px}img{width:100%;height:auto}.gold{background:#fff4da;padding:12px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:6px;border:1px solid #ddd;text-align:left}a{color:#2454aa}details{margin:16px 0}summary{cursor:pointer}</style>
<h1>Action delta：真实模型输入</h1><p>截图来自本地数据。页面中的参考标签仅用于对照，不进入下面的模型输入。增删描述 OCR 可见文字变化；字号和预算过滤状态可展开检查。没有运行 T5 预测或 BiFact。</p>'''
    (args.output_dir / 'index.html').write_text(document + '<nav>' + nav + '</nav>' + ''.join(articles) + '</html>', encoding='utf-8')
    print('Viewer:', args.output_dir / 'index.html')


if __name__ == '__main__':
    main()
