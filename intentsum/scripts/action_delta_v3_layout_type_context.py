"""Layout-only ablations of v3 + native TYPE, sharing all upstream decisions.

The frozen v3 renderer selects pages, OCR cells, action targets and font rows
once. Only the serialization below depends on the chosen layout.
"""
from collections import defaultdict
import hashlib
import os
from pathlib import Path

import action_delta_v3_context as base
import action_delta_v3_grid2_type_context as final
from action_delta_v2_context import PREFIX as V3_PREFIX, REGIONS, Settings, center, group_lines, quote, region
from action_delta_v3_font import FontSettings

VERSION = 'action_delta_v3_layout_type'
VARIANTS = ('none', '3x1', '3x2', '3x3')
LAYOUT = os.environ.get('AC_LAYOUT', '3x2')
if LAYOUT not in VARIANTS:
    raise ValueError(f'AC_LAYOUT must be one of {VARIANTS}, got {LAYOUT!r}')


def instruction(layout):
    if layout == 'none':
        return (
            'Infer the overall user intent from GUI actions and OCR text. '
            'NONE means no OCR text is available on that screen. '
            'Initial and new pages show all available text. '
            'On the same page, only newly visible or updated text is shown. '
            'UNKNOWN_TRANSITION marks missing actions between observed screens.'
        )
    if layout == '3x1':
        return V3_PREFIX
    return final.prefix({'3x2': 'grid2', '3x3': 'grid3'}[layout])


PREFIX = instruction(LAYOUT)


def configuration():
    result = final.configuration()
    digest = hashlib.sha256(result['implementation_sha256'].encode())
    for name in ('action_delta_v3_layout_type_context.py', 'action_delta_v3_layout_type_cache.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent/name).read_bytes())
    cols = 0 if LAYOUT == 'none' else int(LAYOUT[-1])
    result.update(
        version=VERSION, implementation_sha256=digest.hexdigest(),
        base_context_mode=final.VERSION, revision='layout_ablation_v1',
        layout_variant=LAYOUT, layout_rows=0 if cols == 0 else 3,
        layout_columns=cols, action_columns=cols, protected_prefix=PREFIX,
        explicit_region_labels=LAYOUT != 'none',
        line_grouping='global_reading_order' if LAYOUT == 'none' else 'raw_cell_center_partition_then_group_within_block',
        action_wording='native_TYPE; OCR_target_and_matching_unchanged; positions_follow_layout',
        font_decisions='frozen_v3_before_layout_and_type_insertion',
    )
    return result


def render(result, observations, layout):
    if layout not in VARIANTS:
        raise ValueError(f'Unknown layout: {layout}')
    # Preserve the selected final method byte-for-byte for the 3x2 reference.
    if layout in ('3x2', '3x3'):
        return final._render_grid(result, observations, {'3x2': 'grid2', '3x3': 'grid3'}[layout])

    sections = result['input_prompt'][len(V3_PREFIX)+2:].split('\n\n')
    events = result['selected_events']
    if len(sections) != len(events)+1:
        raise ValueError('V3 sections do not align with selected events')
    for event in events:
        target = event['target']
        if target['kind'] == 'ocr' and layout == '3x1':
            old = ' on '+quote(target['text'])
            new = old+' at '+region(event['xy'][1])
        elif target['kind'] == 'region' and layout == 'none':
            old, new = ' on '+target['region'], ''
        else:
            continue
        index = event['index']
        header, *body = sections[index].split('\n', 1)
        if old not in header:
            raise ValueError(f'Action target not found in section {index}')
        sections[index] = header.replace(old, new, 1)+('\n'+body[0] if body else '')

    ordered = sorted(observations, key=lambda o:o.order)
    by_id = {o.id:{c.id:c for c in o.cells} for o in ordered}
    blocks = [(0, ordered[0].id, result['initial_regions'], True)]
    blocks.extend((e['index'], e['after'], e['regions'], e['page_kind'] == 'new')
                  for e in events if e['regions'])
    for index, obs_id, regions, full in blocks:
        cells = by_id[obs_id]
        retained = {cid for lines in regions.values() for line in lines for cid in line['cell_ids']}
        buckets = defaultdict(list)
        key_for = lambda cell: region(center(cell)[1]) if layout == '3x1' else 'screen'
        for cid in sorted(retained):
            buckets[key_for(cells[cid])].append(cells[cid])
        omitted = set()
        if not result.get('font_filter', {}).get('reverted_no_token_saving', False):
            for row in result.get('font_filter', {}).get('rows', []):
                if row['section'] == index and row['decision'] == 'drop':
                    omitted.update(key_for(cells[cid]) for cid in row['cell_ids'])
        output = [sections[index].split('\n', 1)[0]]
        for key in REGIONS if layout == '3x1' else ('screen',):
            lines = group_lines(buckets[key], Settings.from_env())
            if full or lines or key in omitted:
                if layout == '3x1':
                    output.append(key+':')
                output.extend(quote(line['text']) for line in lines)
                if not lines:
                    output.append('SMALL_TEXT_OMITTED (small text filtered)' if key in omitted else 'NONE')
        sections[index] = '\n'.join(output)
    return instruction(layout)+'\n\n'+'\n\n'.join(sections)


def compress_trajectory(observations, actions, token_count, settings=None, font_settings=None, token_budget=None):
    result = base.compress_trajectory(observations, actions, token_count, settings=settings,
                                     font_settings=font_settings, token_budget=token_budget)
    before_type = render(result, observations, LAYOUT)
    # Reuse the exact native-TYPE insertion function. Its prefix check is
    # adapted without mutating module globals or touching literal OCR text.
    adapted = final.PREFIX+before_type[len(PREFIX):]
    typed, additions = final.add_native_type(adapted, result['selected_events'], actions)
    prompt = PREFIX+typed[len(final.PREFIX):]
    cols = 0 if LAYOUT == 'none' else int(LAYOUT[-1])
    result.update(version=VERSION, input_prompt=prompt, native_type_additions=additions,
                  layout_variant=LAYOUT, layout_rows=0 if cols == 0 else 3, layout_columns=cols)
    result['stats'].update(input_tokens_before_type=token_count(before_type),
                           input_tokens=token_count(prompt), native_type_events=len(additions))
    return result
