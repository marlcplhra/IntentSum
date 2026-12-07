"""Export complete v2 inputs and an offline viewer, without a length limit."""
import argparse
import base64
import html
import io
import json
from pathlib import Path

from PIL import Image
from transformers import T5Tokenizer

from action_delta_data import load_action_delta
from action_delta_v2_context import configuration
from action_delta_v2_cache import build_evidence_records
from evidence_data import discover_evidence_episodes


def main():
    project=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=['android_control','memgui3k','aitz'])
    parser.add_argument('--data_root',required=True,type=Path)
    parser.add_argument('--ocr_root',required=True,type=Path)
    parser.add_argument('--split',required=True)
    parser.add_argument('--model',default=str(project.parent/'LLM/flan-t5-base'))
    parser.add_argument('--ocr_thresh',type=float,default=.8)
    parser.add_argument('--count',type=int,default=3)
    parser.add_argument('--episodes',nargs='+')
    parser.add_argument('--output_dir',type=Path,required=True)
    args=parser.parse_args()
    if args.count<1:
        parser.error('--count must be positive')
    episodes=discover_evidence_episodes(args.data_root/args.split,args.dataset)
    if args.episodes:
        lookup={p.name:p for p in episodes}
        missing=set(args.episodes)-lookup.keys()
        if missing:
            parser.error(f'Episodes not found: {sorted(missing)}')
        episodes=[lookup[name] for name in args.episodes]
    else:
        n=min(args.count,len(episodes))
        episodes=[episodes[round(i*(len(episodes)-1)/max(1,n-1))] for i in range(n)]
    tokenizer=T5Tokenizer.from_pretrained(args.model,local_files_only=True)
    ocr_root=args.ocr_root if args.dataset=='memgui3k' else args.ocr_root/args.split
    rows,stats=build_evidence_records(episodes,ocr_root,tokenizer,None,args.ocr_thresh,True,args.split,args.dataset)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    articles,cases=[],[]
    for episode,row in zip(episodes,rows):
        metadata=row['context_compression'];prompt=row['input_prompt']
        assert len(tokenizer.encode(prompt,add_special_tokens=True,verbose=False))==metadata['stats']['input_tokens']
        directory=args.output_dir/episode.name
        directory.mkdir(exist_ok=True)
        (directory/'model_input.txt').write_text(prompt+'\n',encoding='utf-8')
        case=dict(dataset=args.dataset,split=args.split,episode=str(episode.resolve()),ocr_root=str(ocr_root.resolve()),
                  gold_for_reference=row['target_intent'],compression=dict(metadata,input_prompt=prompt),
                  source_length_limit=None)
        (directory/'case.json').write_text(json.dumps(case,ensure_ascii=False,indent=2)+'\n')
        observations,_,_=load_action_delta(episode,ocr_root,args.dataset,args.ocr_thresh,True)
        selected={page['id']:set(page['cell_ids']) for page in metadata['selected_pages']}
        figures=[]
        for observation in observations:
            with Image.open(observation.image_path) as raw:
                preview=raw.convert('RGB');preview.thumbnail((300,620))
                buffer=io.BytesIO();preview.save(buffer,'JPEG',quality=75)
            encoded=base64.b64encode(buffer.getvalue()).decode()
            cells=''.join(f'<tr><td>{cell.id}</td><td>{html.escape(cell.text)}</td><td>'
                          f'{"输出或目标引用" if cell.id in selected.get(observation.id,set()) else "复用上一屏或未显示"}</td></tr>'
                          for cell in observation.cells)
            figures.append(f'<figure><figcaption>{observation.id} / source step {observation.source_step}</figcaption>'
                           f'<img loading="lazy" src="data:image/jpeg;base64,{encoded}" alt="{observation.id}">'
                           f'<details><summary>原始 OCR 框文本</summary><table>{cells}</table></details></figure>')
        events=''.join(f'<tr><td>{e["index"]}</td><td>{html.escape(e["action_type"])}</td>'
                       f'<td>{e["page_kind"]}</td><td>{e["reason"]}</td>'
                       f'<td>{html.escape(e["target"]["text"] or e["target"]["region"] or "—")}</td></tr>'
                       for e in metadata['selected_events'])
        cases.append(dict(episode=episode.name,stats=metadata['stats'],
                          input_path=f'{episode.name}/model_input.txt',metadata_path=f'{episode.name}/case.json'))
        articles.append(f'<article id="{html.escape(episode.name)}"><h2>{html.escape(episode.name)}</h2>'
                        f'<p class="gold">参考标签（不进入输入）：{html.escape(row["target_intent"])}</p>'
                        f'<p>{metadata["stats"]["input_tokens"]} tokens；输入长度无上限，完整保留。</p>'
                        f'<p><a href="{episode.name}/model_input.txt">模型输入 TXT</a> · '
                        f'<a href="{episode.name}/case.json">完整来源 JSON</a></p>'
                        f'<pre>{html.escape(prompt)}</pre><details><summary>页面判定和目标选择</summary>'
                        f'<table><tr><th>编号</th><th>动作</th><th>页面</th><th>判定依据</th><th>目标</th></tr>{events}</table>'
                        f'</details><div class="frames">'+''.join(figures)+'</div></article>')
        print(f'{args.dataset}/{episode.name}: {metadata["stats"]["input_tokens"]} tokens -> {directory/"model_input.txt"}',flush=True)
    manifest=dict(version='action_delta_v2',dataset=args.dataset,split=args.split,configuration=configuration(),
                  tokenizer=str(Path(args.model).resolve()),source_length_limit=None,cases=cases,preprocessing_stats=stats)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    nav=' · '.join(f'<a href="#{html.escape(c["episode"])}">{html.escape(c["episode"])}</a>' for c in cases)
    style='''body{font:16px/1.6 system-ui,sans-serif;max-width:1300px;margin:30px auto;padding:0 20px;color:#203040;background:#f4f6fa}
article{margin:25px 0;padding:22px;background:white;border-radius:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:20px;background:#122033;color:#e1ebfa;font:14px/1.6 monospace}.frames{display:flex;gap:16px;overflow:auto;align-items:start}figure{margin:0;min-width:260px;max-width:300px}img{width:100%;height:auto}.gold{padding:12px;background:#fff3d9}table{border-collapse:collapse;font-size:13px;width:100%}td,th{border:1px solid #ddd;padding:5px;text-align:left}details{margin:15px 0}a{color:#2454aa}summary{cursor:pointer}'''
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    document+='<title>Action delta v2 输入样例</title><style>'+style+'</style><h1>Action delta v2：完整模型输入</h1>'
    document+='<p>按 sample_input.md 的自然语言格式生成；仅同行合并，没有字号删除或预算筛选。截图用于核查，不进入模型输入。这里没有运行模型推理或 BiFact。</p>'
    (args.output_dir/'index.html').write_text(document+'<nav>'+nav+'</nav>'+''.join(articles)+'</html>')
    print('Viewer:',args.output_dir/'index.html')


if __name__=='__main__':
    main()
