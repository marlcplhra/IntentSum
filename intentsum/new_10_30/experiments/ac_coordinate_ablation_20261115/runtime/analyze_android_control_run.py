"""Build an offline, auditable HTML analysis without modifying experiment files.

The model predictions and scores are historical. Intermediate stages are replayed
with the existing adapter/selector and checked against historical compression.
No model generation or evaluator API is called.
"""

import ast
import base64
import csv
import dataclasses
import hashlib
import inspect
import io
import json
import math
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = HERE / 'results_android_control/t5_sft_seed42_evidence_v1_src2048_tgt500_ot0.8'
OUT = RUN / 'diagnostic_report'
REPLAY_SOURCE = OUT / 'replay_source'
# This report describes the original experiment, before OCR/spacing/keyboard
# fixes. Never silently replay historical predictions with today's v1 code.
for name, entry in json.loads((REPLAY_SOURCE / 'manifest.json').read_text()).items():
    actual = hashlib.sha256((REPLAY_SOURCE / name).read_bytes()).hexdigest()
    if actual != entry['sha256']:
        raise ValueError(f'Historical replay source changed: {name}')
sys.path.insert(0, str(REPLAY_SOURCE))

from PIL import Image
from transformers import T5Tokenizer

import evidence_context as engine
from evidence_data import load_android_control_evidence

MODEL = ROOT.parent / 'LLM/flan-t5-base'
OCR = ROOT / 'Android-Control-ocr-results/test'
ADDITIONAL_CASE_IDS = [11, 32, 88, 94, 159, 174, 189, 210, 222, 366]
CASE_IDS = [8, 16, 17, 69, 1, 7, 15, 22, 30, 47, 51, 62, 71, 54] + ADDITIONAL_CASE_IDS


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serial(value):
    if dataclasses.is_dataclass(value):
        return serial(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, set):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    return value


def trace_replay(observations, actions, tokenizer, budget=2048):
    source, start = inspect.getsourcelines(engine.compress_evidence)
    tree = ast.parse(''.join(source))
    decision = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == 'tokens > token_budget')
    decision_line = start + decision.lineno - 1
    events, captured = [], {}
    count = lambda text: len(tokenizer.encode(text, add_special_tokens=True, verbose=False))

    def tracer(frame, event, arg):
        if frame.f_code is not engine.compress_evidence.__code__:
            return None
        loc = frame.f_locals
        if event == 'line' and frame.f_lineno == decision_line:
            ranking = sorted(loc['scores'], key=lambda s: s[:3], reverse=True)
            events.append({
                'iteration': len(events) + 1, 'winner': loc['unit'].id,
                'accepted': loc['tokens'] <= budget, 'tokens_before': loc['current_tokens'],
                'tokens_proposed': loc['tokens'],
                'selected_before': [u.id for u in loc['selected']],
                'proposed_prompt': loc['render'](loc['proposed']),
                'ranking': [[s[3].id, s[0]] for s in ranking],
            })
        elif event == 'return':
            captured.update({
                'units': [dict(id=u.id, observation=u.obs_id,
                               block=serial(u.block), features=serial(u.features),
                               isolated_token_cost=loc['unit_costs'][u.id]) for u in loc['units']],
                'retained_ids': [o.id for o in loc['retained']],
                'groups': serial(loc['groups']), 'visit_ids': loc['visit_ids'],
                'targets': {k: v.id if v else None for k, v in loc['targets'].items()},
                'stop_reason': 'budget_or_remaining_zero_gain' if loc['blocked'] else 'no_positive_gain',
            })
        return tracer

    prior = sys.gettrace()
    try:
        sys.settrace(tracer)
        result = engine.compress_evidence(observations, actions, count, budget)
    finally:
        sys.settrace(prior)
    return result, events, captured


def thumbnail(path, width=432):
    with Image.open(path) as im:
        im = im.convert('RGB')
        im.thumbnail((width, 960))
        stream = io.BytesIO()
        im.save(stream, format='JPEG', quality=83)
    return 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode()


def comparable(compression):
    data = json.loads(json.dumps(compression))
    data.pop('input_prompt', None)
    for page in data['selected_pages']:
        page['image_path'] = str(Path(page['image_path']).resolve())
    return data


def aggregate(predictions, scores):
    stats = [p['context_compression']['stats'] for p in predictions]
    def group(field, ranges):
        result = []
        for lo, hi, label in ranges:
            items = [p for p in predictions if lo <= p['context_compression']['stats'][field] < hi]
            result.append(dict(label=label, n=len(items), f1=statistics.mean(scores[p['sample_idx']]['f1'] for p in items) if items else 0))
        return result
    return {
        'count': len(predictions),
        'f1_one': sum(s['f1'] == 1 for s in scores.values()),
        'f1_zero': sum(s['f1'] == 0 for s in scores.values()),
        'f1_mid': sum(0 < s['f1'] < 1 for s in scores.values()),
        'exact_match': sum(p['gold'].strip().casefold() == p['pred'].strip().casefold() for p in predictions),
        'macro': {k: statistics.mean(s[k] for s in scores.values()) for k in ['precision', 'recall', 'f1']},
        'near_budget': sum(s['input_tokens'] >= 2000 for s in stats),
        'all_pages_selected': sum(s['raw_observations'] == s['selected_observations'] for s in stats),
        'final_page_selected': sum(any(q['source_step'] == p['context_compression']['stats']['raw_observations'] - 1
                                       for q in p['context_compression']['selected_pages']) for p in predictions),
        'avg_tokens': statistics.mean(s['input_tokens'] for s in stats),
        'blocks_selected': sum(s['selected_blocks'] for s in stats),
        'blocks_candidate': sum(s['candidate_blocks'] for s in stats),
        'token_groups': group('input_tokens', [(0,512,'<512'), (512,1024,'512–1023'), (1024,1536,'1024–1535'), (1536,2000,'1536–1999'), (2000,2049,'2000–2048')]),
        'length_groups': group('raw_observations', [(0,4,'1–3 帧'), (4,8,'4–7 帧'), (8,12,'8–11 帧'), (12,20,'12–19 帧'), (20,999,'≥20 帧')]),
        'records': [dict(id=p['sample_idx'], episode=Path(p['traj_path']).name, gold=p['gold'], pred=p['pred'],
                         **scores[p['sample_idx']], **p['context_compression']['stats']) for p in predictions],
    }


def audit_ocr(predictions, scores):
    """A fixed, explicitly heuristic cache audit; this is not OCR accuracy."""
    frames, affected, suspicious = [], set(), []
    for p in predictions:
        episode = Path(p['traj_path']).resolve()
        steps = read_json(next(episode.glob('*.json')))
        names = [Path(s['image_path']).stem for s in steps] + [f'{episode.name}_{len(steps)}']
        for stem in dict.fromkeys(names):
            path = OCR / episode.name / f'{stem}_res.json'
            raw = read_json(path)
            n = len(raw['rec_texts'])
            kept = sum(bool(str(t).strip()) and float(s) >= .8 for t,s in zip(raw['rec_texts'],raw['rec_scores']))
            low = sum(float(s) < .1 for s in raw['rec_scores'])
            degenerate = sum(str(t).strip() in ['', 'S'] for t in raw['rec_texts'])
            flag = n >= 10 and low / n >= .8 and degenerate / n >= .8
            record = dict(sample=p['sample_idx'],frame=stem,raw=n,kept=kept,low_confidence=low,degenerate=degenerate,suspicious=flag)
            frames.append(record)
            if flag:
                suspicious.append(record)
                affected.add(p['sample_idx'])
    return dict(total_frames=len(frames), suspicious_frames=len(suspicious),
        suspicious_trajectories=len(affected), zero_retained_frames=sum(r['kept']==0 for r in frames),
        raw_cells=sum(r['raw'] for r in frames), retained_cells=sum(r['kept'] for r in frames),
        affected_f1=statistics.mean(scores[i]['f1'] for i in affected),
        unaffected_f1=statistics.mean(s['f1'] for i,s in scores.items() if i not in affected),
        rule='原始 OCR 框≥10，且置信度<0.1 的框≥80%，且文本为空或单字母 S 的框≥80%。仅用于标记缓存异常，不代表 OCR 真实准确率；分组差异不是因果效应。',
        suspicious_records=suspicious)


def build_data():
    OUT.mkdir(exist_ok=True)
    config = read_json(RUN / 'inference_config.json')
    predictions = read_json(RUN / 'predictions.json')
    with (RUN / 'bifact/results.csv').open() as f:
        score_rows = list(csv.DictReader(f))
    scores = {int(r['Sample_Index']): dict(precision=float(r['Precision']), recall=float(r['Recall']), f1=float(r['F1_Score'])) for r in score_rows}
    assert len(scores) == len(predictions) == len(score_rows)
    pred_by_id = {p['sample_idx']: p for p in predictions}
    for row in score_rows:
        p = pred_by_id[int(row['Sample_Index'])]
        assert p['gold'] == row['Gold_Label'] and p['pred'] == row['Predicted_Output']
    tokenizer = T5Tokenizer.from_pretrained(MODEL, local_files_only=True)
    tokenizer.truncation_side = 'left'
    cases = []
    for case_id in CASE_IDS:
        p = pred_by_id[case_id]
        episode = Path(p['traj_path']).resolve()
        observations, actions, label = load_android_control_evidence(episode, OCR, config['ocr_thresh'], config['remove_debug_overlay'])
        result, events, trace = trace_replay(observations, actions, tokenizer, config['max_source_length'])
        matched = comparable(result) == comparable(p['context_compression'])
        assert matched, f'Historical compression mismatch: {case_id}'
        assert label['goal'] == p['gold']
        ids = tokenizer(result['input_prompt'], truncation=True, max_length=2048)['input_ids']
        assert len(ids) == result['stats']['input_tokens'] <= 2048
        selected_ids = {b['id'] for page in result['selected_pages'] for b in page['selected_blocks']}
        all_steps = read_json(next(episode.glob('*.json')))
        frames = []
        for obs in observations:
            path = OCR / episode.name / f'{obs.image_path.stem}_res.json'
            raw = read_json(path)
            kept = {c.id for c in obs.cells}
            raw_cells = []
            for i, (text, confidence, polygon) in enumerate(zip(raw['rec_texts'], raw['rec_scores'], raw['rec_polys'])):
                xs, ys = zip(*polygon)
                raw_cells.append(dict(id=i, text=text, confidence=confidence, polygon=polygon,
                    bbox=[min(xs)/obs.width, min(ys)/obs.height, max(xs)/obs.width, max(ys)/obs.height],
                    kept=i in kept, reason='通过' if i in kept else ('空文本' if not str(text).strip() else '置信度 < 0.8')))
            blocks = [dict(**serial(b), text=b.text, selected=b.id in selected_ids) for b in engine.build_layout_blocks(obs)]
            frame_actions = [dict(**serial(a), target_block=trace['targets'].get(a.id)) for a in actions if a.before_obs_id == obs.id]
            frames.append(dict(id=obs.id, step=obs.source_step, width=obs.width, height=obs.height,
                image=thumbnail(obs.image_path), image_path=str(obs.image_path), ocr_path=str(path),
                image_sha256=sha(obs.image_path), ocr_sha256=sha(path),
                raw_ocr=raw_cells, raw_ocr_json=raw, filtered_cells=serial(obs.cells), blocks=blocks, actions=frame_actions,
                source_step=all_steps[obs.order] if obs.order < len(all_steps) else None,
                retained=obs.id in trace['retained_ids'], visit_id=trace['visit_ids'].get(obs.id),
                cached_ocr_visualization=thumbnail(path.with_name(path.name.replace('_res.json','_ocr_res_img.png')),864)
                    if case_id in [7,47] and path.with_name(path.name.replace('_res.json','_ocr_res_img.png')).exists() else None))
        case = dict(id=case_id, episode=episode.name, gold=p['gold'], pred=p['pred'], scores=scores[case_id],
            collection='additional_failures' if case_id in ADDITIONAL_CASE_IDS else 'original',
            historical_compression=p['context_compression'], replay_matches=matched,
            source_json=all_steps, source_path=str(next(episode.glob('*.json'))), source_sha256=sha(next(episode.glob('*.json'))),
            frames=frames, actions=serial(actions), replay=result, iterations=events, trace=trace,
            model_input=dict(prompt=result['input_prompt'], input_ids=ids,
                             decoded=tokenizer.decode(ids, skip_special_tokens=False),
                             tokens=tokenizer.convert_ids_to_tokens(ids),
                             attention_mask=[1]*len(ids), padding='单条展示未补 pad；批处理右侧补 pad，mask=0',
                             actual_truncation=False),
            model_output=dict(text=p['pred'], provenance='predictions.json 历史保存的解码文本；未重新推理。原始生成 token ID / logits / beam 未保存，无法还原。'))
        cases.append(case)
        case_dir = OUT / f'sample_{case_id:04d}'
        case_dir.mkdir(exist_ok=True)
        (case_dir / 'model_input.txt').write_text(result['input_prompt'], encoding='utf-8')
        print(f'case {case_id}: matched={matched}, frames={len(frames)}, tokens={len(ids)}, iterations={len(events)}', flush=True)
    checkpoint = Path(config['checkpoint_path']).parent
    with (checkpoint / 'training_loss.csv').open() as f:
        training = [{k: float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    # Evaluator prompts are parsed as literals; no module import, credentials, or API call.
    evaluator_ast = ast.parse((HERE / 'bifact_evaluator.py').read_text())
    eval_prompts = {n.targets[0].id: ast.literal_eval(n.value) for n in evaluator_ast.body
                    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id in ['PROMPT_PART_1','PROMPT_PART_2']}
    data = dict(generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        run_path=str(RUN), config=config, result=read_json(RUN/'result.json'),
        aggregate=aggregate(predictions,scores), ocr_audit=audit_ocr(predictions,scores), cases=cases, training=training,
        training_config=read_json(checkpoint/'training_config.json'), evaluator_prompts=eval_prompts,
        provenance={str(path.relative_to(ROOT)): sha(path) for path in [RUN/'predictions.json',RUN/'bifact/results.csv',RUN/'inference_config.json',*sorted(REPLAY_SOURCE.glob('*.py'))]},
        replay_source_manifest=read_json(REPLAY_SOURCE/'manifest.json'),
        additional_case_ids=ADDITIONAL_CASE_IDS,
        case_selection_note='保留原有 14 例，新增 10 例低分且任务/错误表现不同的样本；定向选取，不能据此估计错误类型占比。重放使用与原报告哈希匹配的旧版引擎、适配器和原始 OCR 缓存。')
    # The evaluator fingerprints only the sample/gold/pred triplets, not file bytes.
    triplets = [{k: p[k] for k in ['sample_idx', 'gold', 'pred']} for p in predictions]
    data['evaluation_triplets_sha256'] = hashlib.sha256(json.dumps(triplets, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert data['evaluation_triplets_sha256'] == data['result']['predictions_sha256']
    data['evaluation_prompt_matches'] = hashlib.sha256((eval_prompts['PROMPT_PART_1'] + eval_prompts['PROMPT_PART_2']).encode()).hexdigest() == data['result']['evaluator_prompt_sha256']
    (OUT/'report_data.json').write_text(json.dumps(data, ensure_ascii=False, separators=(',',':')),encoding='utf-8')
    return data


def main():
    data = read_json(OUT/'report_data.json') if '--reuse' in sys.argv else build_data()
    if '--data-only' in sys.argv:
        return
    notes = read_json(HERE/'android_control_report_notes.json')
    for case in data['cases']:
        case['analysis'] = notes[str(case['id'])]
        case_dir = OUT / f'sample_{case["id"]:04d}'
        (case_dir/'case.json').write_text(json.dumps(case,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'report_data.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    template = HERE / 'android_control_report_template.html'
    if template.exists():
        payload = json.dumps(data, ensure_ascii=False, separators=(',',':')).replace('</','<\\/')
        html = template.read_text(encoding='utf-8').replace('__REPORT_JSON__',payload)
        html = html.replace('__FONT_DATA__',base64.b64encode((HERE/'android_control_report_font.ttf').read_bytes()).decode())
        html = html.replace('__FONT_LICENSE__',(HERE/'case_studies/evidence_v1/OFL.txt').read_text(encoding='utf-8').replace('</','<\\/'))
        (OUT/'index.html').write_text(html,encoding='utf-8')
        print(f'Wrote {OUT / "index.html"} ({len(html.encode()):,} bytes)',flush=True)


if __name__ == '__main__':
    main()
