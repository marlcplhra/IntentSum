"""Audit all native AC validation inputs under the four module switches."""
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
sys.path.insert(0,str(HERE/'runtime'))
import action_delta_v3_modules_context as modules
import action_delta_v3_grid2_type_context as final
from action_delta_v4_data import load_action_delta
from evidence_data import discover_evidence_episodes
from source_tokenization import configure_tokenizer,tokenize_sources
from transformers import T5Tokenizer


def main():
    output=PROJECT/'output/ac_module_ablation_20261115/real_input_audit'
    output.mkdir(parents=True,exist_ok=True)
    tokenizer=T5Tokenizer.from_pretrained(str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True)
    configure_tokenizer(tokenizer,modules.VERSION)
    count=lambda value:len(tokenizer.encode(value,add_special_tokens=True,verbose=False))
    episodes=discover_evidence_episodes(PROJECT/'Android-Control/validation','android_control')
    lengths={v:[] for v in modules.VARIANTS};totals=Counter();filtered=Counter();saved=0
    for number,episode in enumerate(episodes,1):
        observations,actions,_=load_action_delta(episode,PROJECT/'Android-Control-ocr-results-action-delta-960max/validation',
                                                 'android_control',.8,True)
        expected=final.compress_trajectory(observations,actions,count,token_budget=4096)
        records={}
        for variant in modules.VARIANTS:
            os.environ['AC_MODULE_VARIANT']=variant
            importlib.reload(modules)
            configure_tokenizer(tokenizer,modules.VERSION)
            result=modules.compress_trajectory(observations,actions,count,token_budget=4096)
            records[variant]=result
            if variant=='full':
                assert result['input_prompt']==expected['input_prompt'],episode
                old_ids=tokenize_sources(tokenizer,[expected['input_prompt']],4096)['input_ids'][0]
                new_ids=tokenize_sources(tokenizer,[result['input_prompt']],4096)['input_ids'][0]
                assert old_ids==new_ids,episode
                totals['identical_full_prompts_and_tokens']+=1
            if variant=='no_font':
                assert result['stats']['font_filtered_lines']==0
                for a,b in zip(result['selected_events'],expected['selected_events']):
                    for key in ('target','matches','page_kind'):assert a[key]==b[key],(episode,key)
            if variant=='no_diff':
                raw,_=modules.full_screen_candidates(observations,actions,count,modules.Settings())
                by_id={o.id:o for o in observations}
                for event in raw['selected_events']:
                    if event['after'] is None:continue
                    actual={cid for rows in event['regions'].values() for row in rows for cid in row['cell_ids']}
                    grouped=modules.group_lines(by_id[event['after']].cells,modules.Settings())
                    full={cid for row in grouped for cid in row['cell_ids']}
                    assert actual==full,(episode,event['index'])
            if variant=='no_action':
                assert result['native_type_additions']==[]
                for key in ('selected_events','selected_pages','font_filter','initial_regions'):
                    assert result[key]==expected[key],(episode,key)
                old_sections=expected['input_prompt'][len(final.PREFIX)+2:].split('\n\n')
                new_sections=result['input_prompt'][len(modules.PREFIX)+2:].split('\n\n')
                for section,mapping in zip(new_sections,result['input_screen_sections']):
                    old_index=mapping['source_event'] or 0
                    assert section.split('\n')[1:]==old_sections[old_index].split('\n')[1:],episode
                    assert 'After ' not in section.split('\n',1)[0],episode
            ids=tokenize_sources(tokenizer,[result['input_prompt']],4096)['input_ids'][0]
            all_ids=tokenizer.encode(result['input_prompt'],add_special_tokens=True,verbose=False)
            prefix=tokenizer.protected_prefix_ids
            assert len(ids)<=4096 and ids[:len(prefix)]==prefix
            expected_ids=all_ids if len(all_ids)<=4096 else prefix+all_ids[-(4096-len(prefix)):]
            assert ids==expected_ids,(episode,variant,'tail policy')
            lengths[variant].append(result['stats']['input_tokens'])
            filtered[variant]+=result['stats']['font_filtered_lines']
        totals['episodes']+=1
        if (expected['native_type_additions'] or expected['stats']['font_filtered_lines']) and saved<3:
            for variant,result in records.items():
                (output/f'{episode.name}_{variant}.txt').write_text(result['input_prompt']+'\n')
            saved+=1
        if number%25==0:print(f'Audited {number}/{len(episodes)}',flush=True)
    report=dict(passed=True,split='validation',counts=dict(totals),
        mean_input_tokens={k:sum(v)/len(v) for k,v in lengths.items()},
        over_4096={k:sum(n>4096 for n in v) for k,v in lengths.items()},
        font_filtered_lines=dict(filtered),truncation_policy='preserve_prefix_keep_tail',max_encoded_tokens=4096)
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
