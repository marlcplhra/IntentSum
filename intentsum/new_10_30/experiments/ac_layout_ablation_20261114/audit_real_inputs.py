"""Audit all native AC validation trajectories without training or API calls."""
from collections import Counter
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0,str(HERE/'runtime'))
import action_delta_v3_grid2_type_context as final
import action_delta_v3_layout_type_context as layout
from action_delta_v4_data import load_action_delta
from evidence_data import discover_evidence_episodes
from source_tokenization import configure_tokenizer,tokenize_sources
from transformers import T5Tokenizer


def main():
    output = PROJECT/'output/ac_layout_ablation_20261114/real_input_audit'
    output.mkdir(parents=True,exist_ok=True)
    tokenizer = T5Tokenizer.from_pretrained(str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True)
    configure_tokenizer(tokenizer,layout.VERSION)
    count = lambda value:len(tokenizer.encode(value,add_special_tokens=True,verbose=False))
    episodes = discover_evidence_episodes(PROJECT/'Android-Control/validation','android_control')
    totals = Counter();lengths = {v:[] for v in layout.VARIANTS};saved = False
    for number,episode in enumerate(episodes,1):
        screens,actions,_ = load_action_delta(episode,PROJECT/'Android-Control-ocr-results-action-delta-960max/validation',
                                             'android_control',.8,True)
        baseline = final.compress_trajectory(screens,actions,count,token_budget=4096)
        prompts = {}
        for variant in layout.VARIANTS:
            os.environ['AC_LAYOUT'] = variant
            importlib.reload(layout)
            configure_tokenizer(tokenizer,layout.VERSION)
            result = layout.compress_trajectory(screens,actions,count,token_budget=4096)
            for key in ('selected_events','selected_pages','font_filter','initial_regions','native_type_additions'):
                assert result[key] == baseline[key],(episode,variant,key)
            if variant == '3x2':
                assert result['input_prompt'] == baseline['input_prompt'],episode
                expected = tokenize_sources(tokenizer,[baseline['input_prompt']],4096)['input_ids'][0]
                actual = tokenize_sources(tokenizer,[result['input_prompt']],4096)['input_ids'][0]
                assert expected == actual,episode
                totals['identical_grid2_prompts_and_tokens'] += 1
            else:
                tokenize_sources(tokenizer,[result['input_prompt']],4096)
            lengths[variant].append(result['stats']['input_tokens'])
            prompts[variant] = result['input_prompt']
        totals['episodes'] += 1
        totals['native_type_events'] += len(baseline['native_type_additions'])
        totals['font_filtered_lines'] += baseline['stats']['font_filtered_lines']
        if baseline['native_type_additions'] and not saved:
            for variant,prompt in prompts.items():
                (output/f'{episode.name}_{variant}.txt').write_text(prompt+'\n')
            saved = True
        if number % 25 == 0:print(f'Audited {number}/{len(episodes)}',flush=True)
    result = dict(passed=True,split='validation',counts=dict(totals),
                  mean_input_tokens={k:sum(v)/len(v) for k,v in lengths.items()},
                  over_4096={k:sum(n>4096 for n in v) for k,v in lengths.items()},
                  invariant_fields=['selected_events','selected_pages','font_filter','initial_regions','native_type_additions'])
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':main()
