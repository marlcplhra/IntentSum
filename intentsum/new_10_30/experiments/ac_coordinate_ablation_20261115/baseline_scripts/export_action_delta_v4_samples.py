"""Export v4 model-visible inputs, protected-prefix truncation, and screenshots."""
import argparse
import base64
import csv
import html
import io
import json
from pathlib import Path

from PIL import Image
from transformers import T5Tokenizer

from action_delta_v4_data import load_action_delta
from source_tokenization import configure_tokenizer, tokenize_sources, decode_source, validate_source_limit
from evidence_data import discover_evidence_episodes


def main():
    project=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context_mode', default='action_delta_v4', choices=['action_delta_v4', 'action_delta_v4_grid2_final'])
    parser.add_argument('--dataset',required=True,choices=['android_control','memgui3k','aitz'])
    parser.add_argument('--data_root',required=True,type=Path)
    parser.add_argument('--ocr_root',required=True,type=Path)
    parser.add_argument('--split',required=True)
    parser.add_argument('--model',default=str(project.parent/'LLM/flan-t5-base'))
    parser.add_argument('--ocr_thresh',type=float,default=.8)
    parser.add_argument('--count',type=int,default=3)
    parser.add_argument('--max_source_length',type=int,default=2048)
    parser.add_argument('--token_budget',type=int,default=None,
                        help='Source token budget; must match max_source_length when provided (font filtering is off)')
    parser.add_argument('--episodes',nargs='+')
    parser.add_argument('--output_dir',type=Path,required=True)
    args=parser.parse_args()
    import importlib
    context = importlib.import_module(args.context_mode + '_context')
    configuration, render_unfiltered = context.configuration, context.render_unfiltered
    build_evidence_records = importlib.import_module(args.context_mode + '_cache').build_evidence_records
    if args.token_budget is not None and args.token_budget != args.max_source_length:
        parser.error('--token_budget must match --max_source_length')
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
    tokenizer=configure_tokenizer(T5Tokenizer.from_pretrained(args.model,local_files_only=True),args.context_mode)
    validate_source_limit(tokenizer,args.max_source_length)
    ocr_root=args.ocr_root if args.dataset=='memgui3k' else args.ocr_root/args.split
    rows,stats=build_evidence_records(episodes,ocr_root,tokenizer,args.max_source_length,args.ocr_thresh,True,args.split,args.dataset)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    tokenizer.save_pretrained(args.output_dir/'tokenizer')
    articles,cases,printed=[],[],[]
    for episode,row in zip(episodes,rows):
        metadata=row['context_compression'];prompt=row['input_prompt']
        assert len(tokenizer.encode(prompt,add_special_tokens=True,verbose=False))==metadata['stats']['input_tokens']
        directory=args.output_dir/episode.name
        directory.mkdir(exist_ok=True)
        full_ids=tokenizer.encode(prompt,verbose=False)
        encoded=tokenize_sources(tokenizer,[prompt],args.max_source_length)
        ids=encoded['input_ids'][0]
        decoded=decode_source(tokenizer,ids)
        discarded=len(full_ids)-len(ids)
        assert full_ids.count(tokenizer.convert_tokens_to_ids('\n'))==prompt.count('\n')
        assert ids[:len(tokenizer.protected_prefix_ids)]==tokenizer.protected_prefix_ids
        (directory/'model_input.txt').write_text(decoded,encoding='utf-8')
        (directory/'prompt_before_truncation.txt').write_text(prompt,encoding='utf-8')
        (directory/'input_ids.json').write_text(json.dumps(dict(input_ids=ids,attention_mask=encoded['attention_mask'][0],
            full_input_ids=full_ids,newline_token_id=tokenizer.convert_tokens_to_ids('\n')),indent=2)+'\n')
        printed.append(f'===== {episode.name} =====\nBefore font filter: {metadata["stats"]["input_tokens_before_font_filter"]} tokens; '
                       f'after font filter: {len(full_ids)}; actual model input: {len(ids)}; discarded body tokens: {discarded}\n'
                       f'Protected prefix: {len(tokenizer.protected_prefix_ids)} tokens including separating newlines.\n'
                       f'ACTUAL V4 INPUT_IDS DECODE (special tokens retained; newlines encoded):\n{decoded}\n')
        case=dict(dataset=args.dataset,split=args.split,episode=str(episode.resolve()),ocr_root=str(ocr_root.resolve()),
                  gold_for_reference=row['target_intent'],compression=dict(metadata,input_prompt=prompt),
                  source_length_limit=args.max_source_length,model_input_tokens=len(ids),discarded_body_tokens=discarded,
                  protected_prefix_tokens=len(tokenizer.protected_prefix_ids),newline_token_id=tokenizer.convert_tokens_to_ids('\n'))
        (directory/'case.json').write_text(json.dumps(case,ensure_ascii=False,indent=2)+'\n')
        observations,actions,_=load_action_delta(episode,ocr_root,args.dataset,args.ocr_thresh,True)
        unfiltered=render_unfiltered(observations,actions,
            lambda value:len(tokenizer.encode(value,add_special_tokens=True,verbose=False)))
        assert unfiltered['stats']['input_tokens']==metadata['stats']['input_tokens_before_font_filter']
        (directory/'prompt_before_font_filter.txt').write_text(unfiltered['input_prompt'],encoding='utf-8')
        font=metadata['font_filter']
        (directory/'font_filter_audit.json').write_text(json.dumps(font,ensure_ascii=False,indent=2)+'\n')
        with (directory/'font_filter_audit.tsv').open('w',newline='') as handle:
            columns=['section','observation_id','region','text','cell_ids','whole_row_cell_ids',
                     'line_height','screen_reference_height','height_ratio','decision','protected_reasons','reason']
            writer=csv.DictWriter(handle,fieldnames=columns,delimiter='\t')
            writer.writeheader();writer.writerows(font['rows'])
        font_rows=''.join('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in (
            row['section'],row['observation_id'],row['cell_ids'],row['whole_row_cell_ids'],row['text'],
            f'{row["height_ratio"]:.3f}' if row['height_ratio'] else '—',row['decision'],
            ', '.join(row['protected_reasons']) or row['reason']))+'</tr>' for row in font['rows'])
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
        cases.append(dict(episode=episode.name,stats=metadata['stats'],model_input_tokens=len(ids),discarded_body_tokens=discarded,
                          input_path=f'{episode.name}/model_input.txt',metadata_path=f'{episode.name}/case.json'))
        articles.append(f'<article id="{html.escape(episode.name)}"><h2>{html.escape(episode.name)}</h2>'
                        f'<p class="gold">参考标签（不进入输入）：{html.escape(row["target_intent"])}</p>'
                        f'<p>字号筛选：{unfiltered["stats"]["input_tokens"]} → {len(full_ids)} tokens，'
                        f'整行删除 {metadata["stats"]["font_filtered_lines"]} 行；编码截断后 {len(ids)} tokens；完整保留任务说明与换行。</p>'
                        f'<p><a href="{episode.name}/model_input.txt">实际模型输入解码 TXT</a> · '
                        f'<a href="{episode.name}/prompt_before_truncation.txt">截断前 prompt</a> · '
                        f'<a href="{episode.name}/input_ids.json">准确 token IDs</a> · '
                        f'<a href="{episode.name}/case.json">完整来源 JSON</a></p>'
                        f'<p><a href="{episode.name}/prompt_before_font_filter.txt">字号筛选前 prompt</a> · '
                        f'<a href="{episode.name}/font_filter_audit.tsv">逐行筛选明细 TSV</a></p>'
                        f'<details><summary>整行字号筛选明细（mode={font["mode"]}, alpha={font["alpha"]}）</summary>'
                        '<table><tr><th>步骤</th><th>屏幕</th><th>候选框</th><th>完整行框</th><th>原文</th>'
                        f'<th>高度比例</th><th>保留/删除</th><th>依据</th></tr>{font_rows}</table></details>'
                        f'<h3>实际模型输入（由 IDs 解码，含真实换行 token）</h3><pre>{html.escape(decoded)}</pre>'
                        f'<details><summary>截断前完整 prompt</summary><pre>{html.escape(prompt)}</pre></details><details><summary>页面判定和目标选择</summary>'
                        f'<table><tr><th>编号</th><th>动作</th><th>页面</th><th>判定依据</th><th>目标</th></tr>{events}</table>'
                        f'</details><div class="frames">'+''.join(figures)+'</div></article>')
        print(f'{args.dataset}/{episode.name}: {len(full_ids)} -> {len(ids)} tokens, removed body={discarded}; prefix and newlines verified',flush=True)
    manifest=dict(version=args.context_mode,dataset=args.dataset,split=args.split,configuration=configuration(),
                  tokenizer=str(Path(args.model).resolve()),source_length_limit=args.max_source_length,cases=cases,preprocessing_stats=stats)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    nav=' · '.join(f'<a href="#{html.escape(c["episode"])}">{html.escape(c["episode"])}</a>' for c in cases)
    style='''body{font:16px/1.6 system-ui,sans-serif;max-width:1300px;margin:30px auto;padding:0 20px;color:#203040;background:#f4f6fa}
article{margin:25px 0;padding:22px;background:white;border-radius:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:20px;background:#122033;color:#e1ebfa;font:14px/1.6 monospace}.frames{display:flex;gap:16px;overflow:auto;align-items:start}figure{margin:0;min-width:260px;max-width:300px}img{width:100%;height:auto}.gold{padding:12px;background:#fff3d9}table{border-collapse:collapse;font-size:13px;width:100%}td,th{border:1px solid #ddd;padding:5px;text-align:left}details{margin:15px 0}a{color:#2454aa}summary{cursor:pointer}'''
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
    document+='<title>Action delta v4 输入样例</title><style>'+style+'</style><h1>Action delta v4：实际模型输入</h1>'
    document+='<p>动作目标按框内、极近邻、同一行、距离回退依次匹配，只取一个文字框；TYPE 包含原始输入文字，有坐标的动作显示所在区域。字号过滤固定关闭。末屏通过原有逐动作页面差分展示，序列末尾不额外重复完整末屏；若动作没有连续后续截图，会明确注明其结果未观察到。编码时保留任务说明、换行和轨迹末尾，仍遵守总 token 预算。截图用于核查，不进入模型输入。这里没有运行模型推理或 BiFact，参考标签不是预测。</p>'
    if args.context_mode == 'action_delta_v4_grid2_final':
        document = document.replace('Action delta v4', 'Final v4 + 3×2')
        document += '<p>OCR 和原生动作位置均划为 3 行 × 2 列；OCR 框按中心点分区，仅在分区内部合并同行文字。</p>'
    (args.output_dir/'index.html').write_text(document+'<nav>'+nav+'</nav>'+''.join(articles)+'</html>')
    (args.output_dir/'all_model_inputs.txt').write_text('\n\n'.join(printed),encoding='utf-8')
    print('Viewer:',args.output_dir/'index.html')


if __name__=='__main__':
    main()
