"""Final v4 (nearby first, no font filter, no extra final screen) with a 3x2 grid.

The parent renderer decides OCR retention, page transitions and target identity.
Only spatial serialization changes: partition raw OCR boxes before line merging,
and describe native action coordinates using the same six screen regions.
"""
import hashlib
from pathlib import Path

import action_delta_v4_context as base
from action_delta_v2_context import center, group_lines, region


VERSION = 'action_delta_v4_grid2_final'
BASE_REVISION = 'nearby_first_no_final_screen_no_font'
REVISION = 'nearby_first_no_final_screen_no_font_grid3x2'
Settings = base.Settings
REGIONS = tuple(f'{row} {column}' for row in ('TOP', 'MIDDLE', 'BOTTOM')
                for column in ('LEFT', 'RIGHT'))
PREFIX = base.PREFIX.replace(
    'NONE means', 'LEFT and RIGHT refer to the left and right halves of the screen. NONE means'
).replace('all three regions', 'all six regions')


def configuration():
    result = base.configuration()
    parent_hash = result['implementation_sha256']
    digest = hashlib.sha256(parent_hash.encode())
    for name in ('action_delta_v4_grid2_final_context.py', 'action_delta_v4_grid2_final_cache.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent / name).read_bytes())
    result.update(
        version=VERSION, revision=REVISION, implementation_sha256=digest.hexdigest(),
        base_context_mode='action_delta_v4', base_revision=BASE_REVISION,
        base_implementation_sha256=parent_hash,
        protected_prefix=PREFIX, layout_variant='grid2', layout_rows=3, layout_columns=2,
        line_grouping='raw_cell_center_partition_then_group_within_block',
        action_region_policy='native_coordinates_only; three_rows_two_columns',
        ocr_augmentation=False,
    )
    return result


def grid_region(xy):
    return region(xy[1]) + (' LEFT' if xy[0] < .5 else ' RIGHT')


def _grid_lines(observation, original_regions, settings, full):
    retained = {cid for lines in original_regions.values() for line in lines for cid in line['cell_ids']}
    buckets = {name: [] for name in REGIONS}
    for cell in observation.cells:
        if cell.id in retained:
            buckets[grid_region(center(cell))].append(cell)
    result = {}
    for name, cells in buckets.items():
        lines = group_lines(cells, settings)
        for line in lines:
            line['region'] = name
        if full or lines:
            result[name] = lines
    return result


def _section(index, description, regions):
    lines = [f'{index}. {description}']
    for name, values in regions.items():
        lines.append(name + ':')
        lines.extend(base.quote(line['text']) for line in values)
        if not values:
            lines.append('NONE')
    return '\n'.join(lines)


def compress_trajectory(observations, actions, token_count, settings=None, font_settings=None, token_budget=None):
    settings = settings or Settings.from_env()
    result = base.compress_trajectory(observations, actions, token_count, settings, font_settings, token_budget)
    ordered = sorted(observations, key=lambda o: o.order)
    by_id = {o.id: o for o in ordered}
    initial = _grid_lines(ordered[0], result['initial_regions'], settings, True)
    sections = [_section(0, 'Initial screen:', initial)]
    result['initial_regions'] = initial
    for event in result['selected_events']:
        xy = event['xy']
        description = base.describe_action(event['action_type'], xy, event['target'], event['typed_text'])
        if base.valid_xy(xy):
            # Replace only the suffix; literal TYPE/target text can contain region words.
            old_suffix = ' in the ' + region(xy[1]) + ' region'
            assert description.endswith(old_suffix)
            description = description[:-len(old_suffix)] + ' in the ' + grid_region(xy) + ' region'
            event['action_region'] = grid_region(xy)
            if event['target'].get('region') is not None:
                event['target']['region'] = grid_region(xy)
        if event['page_kind'] == 'unobserved':
            header = f'After {description}, the result is not observed.'
        elif event['page_kind'] == 'new':
            header = f'After {description}, a new page appears:'
        elif event['regions']:
            header = f'After {description}, these are added:'
        else:
            header = f'After {description}, no new text.'
        if event['regions']:
            event['regions'] = _grid_lines(by_id[event['after']], event['regions'], settings,
                                          event['page_kind'] == 'new')
        sections.append(_section(event['index'], header, event['regions']))
    result['input_prompt'] = PREFIX + '\n\n' + '\n\n'.join(sections)
    result.update(version=VERSION, revision=REVISION, base_revision=BASE_REVISION,
                  layout=dict(rows=3, columns=2, regions=list(REGIONS)))
    length = token_count(result['input_prompt'])
    result['stats'].update(input_tokens=length, input_tokens_before_font_filter=length)
    return result


def render_unfiltered(observations, actions, token_count, settings=None):
    return compress_trajectory(observations, actions, token_count, settings)
