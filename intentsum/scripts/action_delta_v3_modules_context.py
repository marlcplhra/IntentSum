"""One-module-at-a-time ablations of v3+3x2+TYPE, with protected-prefix/tail input.

no_font: disable whole-row font filtering.
no_diff: serialize full OCR at every existing observed screen, preserving the
         original matches only for the shared font-protection rules.
no_action: remove explicit action headers/targets/locations/native TYPE from
           the prompt; keep the reference OCR/diff/font decisions fixed.
"""
from copy import deepcopy
from dataclasses import replace
import hashlib
import os
from pathlib import Path

import action_delta_v3_context as base
import action_delta_v3_grid2_type_context as final
from action_delta_v2_context import PREFIX as V3_PREFIX, REGIONS, NAMES, Settings, group_lines, quote
from action_delta_v3_font import FontSettings, filter_rows

VERSION='action_delta_v3_modules'
VARIANTS=('full','no_font','no_diff','no_action')
VARIANT=os.environ.get('AC_MODULE_VARIANT','full')
if VARIANT not in VARIANTS:
    raise ValueError(f'AC_MODULE_VARIANT must be one of {VARIANTS}, got {VARIANT!r}')


def instruction(variant):
    if variant=='no_diff':
        return final.PREFIX.replace(
            'Initial and new pages show all regions. '
            'On the same page, only newly visible or updated text is shown. ',
            'Every observed screen shows all regions, including repeated text. ')
    if variant=='no_action':
        return final.PREFIX.replace(
            'Infer the overall user intent from GUI actions and OCR text. ',
            'Infer the overall user intent from OCR text across successive GUI screens. '
        ).replace('UNKNOWN_TRANSITION marks missing actions between observed screens.','').rstrip()
    return final.PREFIX


PREFIX=instruction(VARIANT)


def configuration():
    result=final.configuration()
    digest=hashlib.sha256(result['implementation_sha256'].encode())
    for name in ('action_delta_v3_modules_context.py','action_delta_v3_modules_cache.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent/name).read_bytes())
    font=FontSettings.from_env()
    if VARIANT=='no_font':font=replace(font,mode='off')
    result.update(version=VERSION,implementation_sha256=digest.hexdigest(),
        base_context_mode=final.VERSION,revision='single_module_ablation_v1',
        ablation_variant=VARIANT,protected_prefix=PREFIX,
        font_filter=dict(result['font_filter'],mode=font.mode),
        modules=dict(font_filter=VARIANT!='no_font',page_diff=VARIANT!='no_diff',action_text=VARIANT!='no_action'),
        font_filter_unit='whole_row_after_full_screen_expansion' if VARIANT=='no_diff' else result['font_filter_unit'],
        page_representation='every_observed_screen_full_ocr' if VARIANT=='no_diff' else 'original_v3_page_delta',
        action_ablation_scope='explicit_prompt_only; internal_target_diff_font_decisions_fixed',
        action_wording='omitted_from_prompt' if VARIANT=='no_action' else result['action_wording'],
        typed_text_source='omitted_from_prompt' if VARIANT=='no_action' else result['typed_text_source'],
        truncation_policy='preserve_prefix_keep_tail',source_budget_policy='at_most_4096_in_experiment_entry',
        no_diff_font_policy='original_font_rules_on_full_screen_candidates; original_match_links_retained')
    return result


def full_screen_candidates(observations,actions,token_count,settings):
    """Expand only OCR candidates; retain observable frames, actions and matches."""
    result=base.render_v2(observations,actions,token_count,settings)
    ordered=sorted(observations,key=lambda o:o.order)
    by_id={o.id:o for o in ordered}
    sections=result['input_prompt'][len(V3_PREFIX)+2:].split('\n\n')
    original_kinds={}
    for event in result['selected_events']:
        if event['after'] is None:
            continue
        target=event['target']
        description=NAMES.get(event['action_type'],event['action_type'].upper())
        if target['kind']=='ocr':description+=' on '+quote(target['text'])
        elif target['kind']=='region':description+=' on '+target['region']
        lines=group_lines(by_id[event['after']].cells,settings)
        regions={name:[line for line in lines if line['region']==name] for name in REGIONS}
        event['regions']=regions
        original_kinds[event['index']]=event['page_kind']
        # The shared font/grid renderers use this internal flag to render full
        # blocks. Restore semantic page_kind after rendering (not all are new).
        event['page_kind']='new'
        body=[f'{event["index"]}. After {description}, the current screen is:']
        for name in REGIONS:
            body.append(name+':')
            body.extend(quote(line['text']) for line in regions[name])
            if not regions[name]:body.append('NONE')
        sections[event['index']]='\n'.join(body)
    result['input_prompt']=V3_PREFIX+'\n\n'+'\n\n'.join(sections)
    result['stats']['input_tokens']=token_count(result['input_prompt'])
    shown={o.id:set() for o in ordered}
    for lines in result['initial_regions'].values():
        shown[ordered[0].id].update(cid for line in lines for cid in line['cell_ids'])
    for event in result['selected_events']:
        shown[event['before']].update(event['target']['cell_ids'])
        if event['after'] is not None:
            for lines in event['regions'].values():
                shown[event['after']].update(cid for line in lines for cid in line['cell_ids'])
    result['selected_pages']=[dict(id=o.id,source_step=o.source_step,cell_ids=sorted(shown[o.id]))
                              for o in ordered if shown[o.id]]
    result['stats']['selected_observations']=len(result['selected_pages'])
    return result,original_kinds


def apply_reference_font(result,observations,token_count,settings,font,token_budget):
    """Same whole-row decisions and no-net-saving fallback as frozen v3."""
    candidate=filter_rows(deepcopy(result),observations,token_count,settings,font,token_budget)
    if candidate['stats']['font_filtered_lines'] and candidate['stats']['input_tokens']>=result['stats']['input_tokens']:
        for row in candidate['font_filter']['rows']:
            if row['decision']=='drop':row.update(decision='keep',reason='no_net_token_saving')
        result['font_filter']=dict(candidate['font_filter'],reverted_no_token_saving=True)
        result['stats'].update(input_tokens_before_font_filter=result['stats']['input_tokens'],
            font_filtered_lines=0,font_filter_enabled=candidate['stats']['font_filter_enabled'],
            font_filter_token_budget=token_budget)
        return result
    return candidate


def remove_action_text(result):
    """Rewrite generated headers, never search/replace literal OCR content."""
    sections=result['input_prompt'][len(final.PREFIX)+2:].split('\n\n')
    events=result['selected_events']
    if len(sections)!=len(events)+1:raise ValueError('Prompt/event alignment differs')
    output=[sections[0]]
    mapping=[dict(section=0,source_event=None,observation='initial')]
    for event in events:
        if event['after'] is None:
            # This section describes only an action with no following image.
            continue
        _,*body=sections[event['index']].split('\n',1)
        index=len(output)
        if event['page_kind']=='new':header=f'{index}. New screen:'
        elif body:header=f'{index}. Screen update, these are added:'
        else:header=f'{index}. Screen update, no new text.'
        output.append(header+('\n'+body[0] if body else ''))
        mapping.append(dict(section=index,source_event=event['index'],observation=event['after']))
    return instruction('no_action')+'\n\n'+'\n\n'.join(output),mapping


def compress_trajectory(observations,actions,token_count,settings=None,font_settings=None,token_budget=None):
    settings=settings or Settings.from_env()
    font=font_settings or FontSettings.from_env()
    if VARIANT=='no_diff':
        raw,kinds=full_screen_candidates(observations,actions,token_count,settings)
        result=apply_reference_font(raw,observations,token_count,settings,font,token_budget)
        grid=final._render_grid(result,observations,'grid2')
        typed,additions=final.add_native_type(grid,result['selected_events'],actions)
        result.update(input_prompt=PREFIX+typed[len(final.PREFIX):],native_type_additions=additions)
        for event in result['selected_events']:
            if event['index'] in kinds:
                event['page_kind']=kinds[event['index']]
                event['render_full_screen']=True
        result['stats'].update(native_type_events=len(additions),full_screen_blocks=1+len(kinds))
    else:
        if VARIANT=='no_font':font=replace(font,mode='off')
        result=final.compress_trajectory(observations,actions,token_count,settings=settings,
                                         font_settings=font,token_budget=token_budget)
        if VARIANT=='no_action':
            result['input_prompt'],result['input_screen_sections']=remove_action_text(result)
            result['native_type_additions']=[]
            result['stats']['native_type_events']=0
    result.update(version=VERSION,ablation_variant=VARIANT,layout_variant='grid2',layout_rows=3,layout_columns=2,
        truncation_policy='preserve_prefix_keep_tail')
    result['stats'].update(input_tokens=token_count(result['input_prompt']),
        input_action_events=0 if VARIANT=='no_action' else len(result['selected_events']))
    return result
