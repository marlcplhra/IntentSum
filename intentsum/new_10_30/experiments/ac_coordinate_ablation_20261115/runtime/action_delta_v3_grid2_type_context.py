"""Historical v3 + 3x2, adding only native TYPE strings after font/grid decisions.

The grid renderer is copied from layout_grid_fulltrain_20261110/layout.py.
V3 target identities, OCR selection, page transitions and action wording remain
unchanged. TYPE payloads never participate in matching or font filtering.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import action_delta_v3_context as base
from action_delta_v2_context import PREFIX as V3_PREFIX, REGIONS, Settings, group_lines, center, quote, region
from action_delta_v3_font import FontSettings

VERSION = 'action_delta_v3_grid2_type'
BASE_EXPERIMENT = 'layout_grid_fulltrain_20261110/full_grid2_test'
BASE_LAYOUT_SHA256 = '2cc3d7a16051220c13d5b460d0c40727a913ddc381c06112e6e2eaba4bb186a3'
VARIANTS = ('baseline', 'action2', 'grid2', 'grid3')

def column(x, columns):
    names = ('LEFT', 'RIGHT') if columns == 2 else ('LEFT', 'CENTER', 'RIGHT')
    return names[min(columns - 1, max(0, int(x * columns)))]

def location(xy, columns):
    return region(xy[1]) + ' ' + column(xy[0], columns)

def prefix(variant):
    if variant == 'baseline':
        return V3_PREFIX
    cols = 3 if variant == 'grid3' else 2
    horizontal = ('LEFT and RIGHT refer to the left and right halves of the screen. '
                  if cols == 2 else
                  'LEFT, CENTER, and RIGHT refer to the left, center, and right thirds of the screen. ')
    result = V3_PREFIX.replace('NONE means', horizontal + 'NONE means')
    if variant.startswith('grid'):
        result = result.replace('all three regions', 'all regions')
    return result

def _render_grid(result, observations, variant):
    if variant == 'baseline':
        return result['input_prompt']
    assert variant in VARIANTS
    cols = 3 if variant == 'grid3' else 2
    columns = ('LEFT', 'RIGHT') if cols == 2 else ('LEFT', 'CENTER', 'RIGHT')
    ordered = sorted(observations, key=lambda o: o.order)
    by_id = {o.id: {c.id: c for c in o.cells} for o in ordered}
    sections = result['input_prompt'][len(V3_PREFIX) + 2:].split('\n\n')
    events = result['selected_events']
    assert len(sections) == len(events) + 1
    for event in events:
        if event['xy'] is None or event['action_type'] not in {'click', 'long_press', 'input_text'}:
            continue
        target = event['target']
        if target['kind'] == 'region':
            old = ' on ' + target['region']
            new = ' on ' + location(event['xy'], cols)
        elif target['kind'] == 'ocr':
            old = ' on ' + quote(target['text'])
            new = old + ' at ' + location(event['xy'], cols)
        else:
            continue
        i = event['index']
        header, *body = sections[i].split('\n', 1)
        assert old in header
        sections[i] = header.replace(old, new, 1) + ('\n' + body[0] if body else '')
    if variant == 'action2':
        return prefix(variant) + '\n\n' + '\n\n'.join(sections)

    blocks = [(0, ordered[0].id, result['initial_regions'], True)]
    blocks.extend((e['index'], e['after'], e['regions'], e['page_kind'] == 'new')
                  for e in events if e['regions'])
    for index, obs_id, regions, full in blocks:
        cells = by_id[obs_id]
        buckets = defaultdict(list)
        omitted = set()
        # Recover retained raw OCR cells before any layout-specific line grouping.
        # Deduplicate cell ids: a multiline OCR cell has multiple cached lines.
        retained = {cid for lines in regions.values() for line in lines for cid in line['cell_ids']}
        raw_buckets = defaultdict(list)
        for cid in retained:
            cell = cells[cid]
            x, y = center(cell)
            raw_buckets[(region(y), column(x, cols))].append(cell)
        for key, members in raw_buckets.items():
            grouped = group_lines(members, Settings.from_env())
            assert all((region(center(cells[cid])[1]), column(center(cells[cid])[0], cols)) == key
                       for line in grouped for cid in line['cell_ids'])
            buckets[key] = [line['text'] for line in grouped]
        if not result.get('font_filter', {}).get('reverted_no_token_saving', False):
            for row in result.get('font_filter', {}).get('rows', []):
                if row['section'] == index and row['decision'] == 'drop':
                    for cid in row['cell_ids']:
                        omitted.add((region(center(cells[cid])[1]), column(center(cells[cid])[0], cols)))
        output = [sections[index].split('\n', 1)[0]]
        for vname in REGIONS:
            for cname in columns:
                key = (vname, cname)
                values = buckets[key]
                if full or values or key in omitted:
                    output.append(vname + ' ' + cname + ':')
                    output.extend(quote(value) for value in values)
                    if not values:
                        output.append('SMALL_TEXT_OMITTED (small text filtered)' if key in omitted else 'NONE')
        sections[index] = '\n'.join(output)
    return prefix(variant) + '\n\n' + '\n\n'.join(sections)

PREFIX = prefix("grid2")


def configuration():
    result = base.configuration()
    digest = hashlib.sha256(result['implementation_sha256'].encode())
    for name in ('action_delta_v3_grid2_type_context.py', 'action_delta_v3_grid2_type_cache.py',
                 'action_delta_v4_data.py', 'OCRTextGUITrajectoryDataset.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent/name).read_bytes())
    result.update(version=VERSION, implementation_sha256=digest.hexdigest(),
        base_context_mode='action_delta_v3', base_experiment=BASE_EXPERIMENT,
        base_layout_sha256=BASE_LAYOUT_SHA256,
        revision='historical_v3_grid2_plus_native_type_only', protected_prefix=PREFIX,
        layout_variant='grid2', layout_rows=3, layout_columns=2, action_columns=2,
        line_grouping='raw_cell_center_partition_then_group_within_block',
        font_decisions='v3_before_grid_and_type_insertion',
        typed_text_source='native_input_text_action_only; preserve_literal_string',
        action_wording='historical_v3_grid2; add_json_string_after_TYPE_only',
        ocr_augmentation=False)
    return result


def add_native_type(prompt, events, actions):
    """Insert literals only into aligned TYPE headers, retaining every other byte."""
    by_source = {}
    for action in actions:
        key = (action.source_step, action.before_obs_id)
        if key in by_source:
            raise ValueError(f'Ambiguous native action alignment: {key}')
        by_source[key] = action
    instruction = PREFIX+'\n\n'
    if not prompt.startswith(instruction):
        raise ValueError('Expected the historical v3 grid2 instruction prefix')
    sections = prompt[len(instruction):].split('\n\n')
    if len(sections) != len(events)+1:
        raise ValueError('V3 grid2 sections do not align with selected events')
    additions = []
    for event in events:
        if event['action_type'] != 'input_text':
            continue
        action = by_source[(event['source_step'], event['before'])]
        if action.action_type != 'input_text':
            raise ValueError('TYPE payload does not align with an input_text action')
        payload = getattr(action, 'typed_text', None)
        if not isinstance(payload, str):
            continue
        index = event['index']
        start = f'{index}. After TYPE'
        if not sections[index].startswith(start) or sections[index][len(start)] not in ' ,':
            raise ValueError(f'Unexpected TYPE header at section {index}')
        literal = json.dumps(payload, ensure_ascii=False)
        sections[index] = start+' '+literal+sections[index][len(start):]
        additions.append(dict(index=index, source_step=event['source_step'], typed_text=payload))
    return instruction+'\n\n'.join(sections), additions


def compress_trajectory(observations, actions, token_count, settings=None, font_settings=None, token_budget=None):
    # Use the original V3 prompt for all page/target/font decisions. Extra TYPE
    # length must not cause additional OCR filtering before the normal truncation.
    result = base.compress_trajectory(observations, actions, token_count,
        settings=settings, font_settings=font_settings, token_budget=token_budget)
    baseline = _render_grid(result, observations, 'grid2')
    prompt, additions = add_native_type(baseline, result['selected_events'], actions)
    result.update(version=VERSION, input_prompt=prompt, native_type_additions=additions,
                  layout_variant='grid2', layout_rows=3, layout_columns=2)
    result['stats'].update(input_tokens_v3_grid2_before_type=token_count(baseline),
                           input_tokens=token_count(prompt), native_type_events=len(additions))
    return result
