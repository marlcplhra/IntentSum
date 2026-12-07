"""Compare coordinates with the frozen final method on native AC validation."""
from collections import Counter
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
sys.path.insert(0,str(HERE/'runtime'))
import action_delta_v3_grid2_type_context as final
import action_delta_v3_xy_type_context as xy
from action_delta_v4_data import load_action_delta
from evidence_data import discover_evidence_episodes
from source_tokenization import configure_tokenizer,tokenize_sources
from transformers import T5Tokenizer


def main():
    output=PROJECT/'output/ac_coordinate_ablation_20261115/real_input_audit'
    output.mkdir(parents=True,exist_ok=True)
    tok=configure_tokenizer(T5Tokenizer.from_pretrained(str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True),xy.VERSION)
    count=lambda value:len(tok.encode(value,add_special_tokens=True,verbose=False))
    totals=Counter();lengths={'3x2':[],'xy':[]};saved=0
    episodes=discover_evidence_episodes(PROJECT/'Android-Control/validation','android_control')
    for number,episode in enumerate(episodes,1):
        screens,actions,_=load_action_delta(episode,PROJECT/'Android-Control-ocr-results-action-delta-960max/validation',
                                           'android_control',.8,True)
        original=final.compress_trajectory(screens,actions,count,token_budget=4096)
        result=xy.compress_trajectory(screens,actions,count,token_budget=4096)
        for key in ('selected_events','selected_pages','font_filter','initial_regions','native_type_additions'):
            assert result[key]==original[key],(episode,key)
        old=original['input_prompt'][len(final.PREFIX)+2:].split('\n\n')
        new=result['input_prompt'][len(xy.PREFIX)+2:].split('\n\n')
        assert len(old)==len(new)
        for a,b in zip(old,new):
            oldbody=[line for line in a.split('\n')[1:] if not line.endswith(':')]
            newbody=[line.split(': ',1)[1] for line in b.split('\n')[1:]]
            assert oldbody==newbody,(episode,'OCR text/order/markers')
        tokenize_sources(tok,[result['input_prompt']],4096)
        lengths['3x2'].append(original['stats']['input_tokens']);lengths['xy'].append(result['stats']['input_tokens'])
        totals['episodes']+=1
        totals['native_type_events']+=len(result['native_type_additions'])
        totals['action_positions']+=len(result['coordinate_annotations']['actions'])
        totals['font_filtered_lines']+=result['stats']['font_filtered_lines']
        for entry in result['coordinate_annotations']['ocr']:
            totals[entry['kind']]+=1
            totals['clipped_ocr_positions']+=any(not 0<=v<=1 for v in entry['xy'])
        if result['native_type_additions'] and saved<3:
            for name,record in [('3x2',original),('xy',result)]:
                (output/f'{episode.name}_{name}.txt').write_text(record['input_prompt']+'\n')
            saved+=1
        if number%25==0:print(f'Audited {number}/{len(episodes)}',flush=True)
    verification=dict(passed=True,split='validation',counts=dict(totals),
        mean_input_tokens={k:sum(v)/len(v) for k,v in lengths.items()},
        over_4096={k:sum(n>4096 for n in v) for k,v in lengths.items()},
        invariant_fields=['selected_events','selected_pages','font_filter','initial_regions','native_type_additions',
                          'serialized_OCR_text_order_and_empty_filtered_markers'])
    (output/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':main()
