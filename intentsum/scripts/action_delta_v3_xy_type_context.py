"""Replace v3+3x2 region words with normalized numeric OCR/action positions.

Keep the reference's six-block traversal, within-block line grouping, OCR
membership, matching, page/font decisions and literal native TYPE payloads.
Only serialized positions and the instruction describing them change.
"""
from collections import defaultdict
import hashlib
import math
from pathlib import Path

import action_delta_v3_context as base
import action_delta_v3_grid2_type_context as final
from action_delta_v2_context import REGIONS, Settings, center, group_lines, quote, region
from action_delta_v3_font import FontSettings

VERSION = 'action_delta_v3_xy_type'
DECIMALS = 3
PREFIX = (
    'Infer the overall user intent from GUI actions and OCR text. '
    'Coordinates (x, y) are normalized to [0, 1] from the upper-left; '
    'x increases rightward and y downward. '
    'Text positions are line-box centers; action positions are interaction points. '
    'Empty or filtered text markers use screen-block centers. '
    'NONE means no OCR text is available in that block. '
    'Initial and new pages show all blocks. '
    'On the same page, only newly visible or updated text is shown. '
    'UNKNOWN_TRANSITION marks missing actions between observed screens.'
)


def coordinate(xy):
    """Clip only the serialized position; matching uses untouched raw geometry."""
    if len(xy) != 2 or not all(math.isfinite(v) for v in xy):
        raise ValueError(f'Expected a finite coordinate pair: {xy!r}')
    x,y = (min(1.,max(0.,float(v))) for v in xy)
    return f'(x={x:.{DECIMALS}f}, y={y:.{DECIMALS}f})'


def configuration():
    result = final.configuration()
    digest = hashlib.sha256(result['implementation_sha256'].encode())
    for name in ('action_delta_v3_xy_type_context.py', 'action_delta_v3_xy_type_cache.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent/name).read_bytes())
    result.update(version=VERSION,implementation_sha256=digest.hexdigest(),
        base_context_mode=final.VERSION,revision='grid2_numeric_xy_v1',
        protected_prefix=PREFIX,layout_variant='xy',explicit_region_labels=False,
        position_representation='normalized_xy',coordinate_decimals=DECIMALS,
        coordinate_origin='upper_left',coordinate_axes='x_right_y_down',
        coordinate_bounds='clip_rendered_values_to_0_1_only',
        ocr_coordinate='center_of_merged_line_union_bbox',action_coordinate='native_interaction_point',
        empty_or_filtered_coordinate='grid2_block_center_not_an_observed_text_position',
        layout_rows=3,layout_columns=2,action_columns=None,
        serialization_order='same_as_v3_grid2; six_blocks_then_reading_order_within_block',
        line_grouping='raw_cell_center_partition_then_group_within_block',
        font_decisions='v3_before_grid_coordinate_and_type_insertion',
        action_wording='historical_v3_grid2; numeric_position_and_native_TYPE_only')
    return result


def render_coordinates(grid_prompt, result, observations):
    instruction = final.PREFIX+'\n\n'
    if not grid_prompt.startswith(instruction):
        raise ValueError('Expected the frozen grid2 prefix')
    sections = grid_prompt[len(instruction):].split('\n\n')
    events = result['selected_events']
    if len(sections) != len(events)+1:
        raise ValueError('Grid2 sections do not align with events')
    action_positions = []
    for event in events:
        target = event['target']
        if target['kind'] not in ('ocr','region'):
            continue
        position = coordinate(event['xy'])
        old_location = final.location(event['xy'],2)
        if target['kind'] == 'ocr':
            lead = ' on '+quote(target['text'])+' at '
        else:
            lead = ' on '
        old,new = lead+old_location,lead+position
        index = event['index']
        header,*body = sections[index].split('\n',1)
        if old not in header:
            raise ValueError(f'Grid2 action location missing in section {index}')
        sections[index] = header.replace(old,new,1)+('\n'+body[0] if body else '')
        action_positions.append(dict(index=index,xy=list(event['xy']),position=position,
                                     old_location=old_location,target_kind=target['kind']))

    ordered = sorted(observations,key=lambda o:o.order)
    by_id = {o.id:{c.id:c for c in o.cells} for o in ordered}
    blocks = [(0,ordered[0].id,result['initial_regions'],True)]
    blocks.extend((e['index'],e['after'],e['regions'],e['page_kind']=='new')
                  for e in events if e['regions'])
    ocr_positions = []
    for index,obs_id,regions,full in blocks:
        cells = by_id[obs_id]
        retained = {cid for lines in regions.values() for line in lines for cid in line['cell_ids']}
        buckets = defaultdict(list)
        key_for = lambda cell:(region(center(cell)[1]),final.column(center(cell)[0],2))
        for cid in sorted(retained):
            buckets[key_for(cells[cid])].append(cells[cid])
        omitted = set()
        if not result.get('font_filter',{}).get('reverted_no_token_saving',False):
            for row in result.get('font_filter',{}).get('rows',[]):
                if row['section']==index and row['decision']=='drop':
                    omitted.update(key_for(cells[cid]) for cid in row['cell_ids'])
        header,*body = sections[index].split('\n',1)
        expected,output = [],[header]
        for row,name in enumerate(REGIONS):
            for col,horizontal in enumerate(('LEFT','RIGHT')):
                key = (name,horizontal)
                lines = group_lines(buckets[key],Settings.from_env())
                if not (full or lines or key in omitted):
                    continue
                expected.append(name+' '+horizontal+':')
                for line in lines:
                    x1,y1,x2,y2 = line['bbox']
                    xy = ((x1+x2)/2,(y1+y2)/2)
                    position = coordinate(xy)
                    value = quote(line['text'])
                    expected.append(value)
                    output.append(position+': '+value)
                    ocr_positions.append(dict(section=index,observation_id=obs_id,kind='text',
                        cell_ids=line['cell_ids'],text=line['text'],bbox=line['bbox'],xy=list(xy),
                        position=position,reference_region=name+' '+horizontal))
                if not lines:
                    marker = 'SMALL_TEXT_OMITTED (small text filtered)' if key in omitted else 'NONE'
                    xy = ((col+.5)/2,(row+.5)/3)
                    position = coordinate(xy)
                    expected.append(marker)
                    output.append(position+': '+marker)
                    ocr_positions.append(dict(section=index,observation_id=obs_id,
                        kind='filtered_block' if key in omitted else 'empty_block',cell_ids=[],
                        text=marker,xy=list(xy),position=position,reference_region=name+' '+horizontal))
        # Fail instead of silently changing the reference's text or traversal.
        if (body[0] if body else '') != '\n'.join(expected):
            raise ValueError(f'OCR membership/order differs from grid2 in section {index}')
        sections[index] = '\n'.join(output)
    return PREFIX+'\n\n'+'\n\n'.join(sections),dict(actions=action_positions,ocr=ocr_positions)


def compress_trajectory(observations,actions,token_count,settings=None,font_settings=None,token_budget=None):
    result = base.compress_trajectory(observations,actions,token_count,settings=settings,
                                     font_settings=font_settings,token_budget=token_budget)
    grid = final._render_grid(result,observations,'grid2')
    positioned,annotations = render_coordinates(grid,result,observations)
    adapted = final.PREFIX+positioned[len(PREFIX):]
    typed,additions = final.add_native_type(adapted,result['selected_events'],actions)
    prompt = PREFIX+typed[len(final.PREFIX):]
    result.update(version=VERSION,input_prompt=prompt,native_type_additions=additions,
        layout_variant='xy',layout_rows=3,layout_columns=2,coordinate_annotations=annotations)
    result['stats'].update(input_tokens_grid2_before_type=token_count(grid),
        input_tokens_coordinates_before_type=token_count(positioned),input_tokens=token_count(prompt),
        native_type_events=len(additions),coordinate_ocr_entries=len(annotations['ocr']),
        coordinate_action_entries=len(annotations['actions']))
    return result
