"""Controlled horizontal-layout variants of the frozen v3 representation.

Never consumes goals, native typed strings, UI trees, or predictions. Font
decisions and page differences are inherited unchanged from a verified v3 cache.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from action_delta_v2_context import PREFIX, REGIONS, Settings, group_lines, center, quote, region, text

VARIANTS = ('baseline', 'action2', 'grid2', 'grid3')


def column(x, columns):
    names = ('LEFT', 'RIGHT') if columns == 2 else ('LEFT', 'CENTER', 'RIGHT')
    return names[min(columns - 1, max(0, int(x * columns)))]


def location(xy, columns):
    return region(xy[1]) + ' ' + column(xy[0], columns)


def prefix(variant):
    if variant == 'baseline':
        return PREFIX
    cols = 3 if variant == 'grid3' else 2
    horizontal = ('LEFT and RIGHT refer to the left and right halves of the screen. '
                  if cols == 2 else
                  'LEFT, CENTER, and RIGHT refer to the left, center, and right thirds of the screen. ')
    result = PREFIX.replace('NONE means', horizontal + 'NONE means')
    if variant.startswith('grid'):
        result = result.replace('all three regions', 'all regions')
    return result


def encode(tokenizer, prompt, variant, limit=4096):
    p = prefix(variant) + '\n\n'
    assert prompt.startswith(p)
    prefix_ids = tokenizer.encode(p, add_special_tokens=False, verbose=False)
    ids = tokenizer.encode(prompt, add_special_tokens=True, verbose=False)
    assert ids[:len(prefix_ids)] == prefix_ids
    full_length = len(ids)
    assert limit > len(prefix_ids) + 1
    if len(ids) > limit:
        ids = prefix_ids + ids[-(limit - len(prefix_ids)):]
    return ids, full_length


def render(result, observations, variant):
    if variant == 'baseline':
        return result['input_prompt']
    assert variant in VARIANTS
    cols = 3 if variant == 'grid3' else 2
    columns = ('LEFT', 'RIGHT') if cols == 2 else ('LEFT', 'CENTER', 'RIGHT')
    ordered = sorted(observations, key=lambda o: o.order)
    by_id = {o.id: {c.id: c for c in o.cells} for o in ordered}
    sections = result['input_prompt'][len(PREFIX) + 2:].split('\n\n')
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


def diagnose(result, observations):
    by_id = {o.id: o for o in observations}
    blocks = [(sorted(observations, key=lambda o: o.order)[0].id, result['initial_regions'])]
    blocks.extend((e['after'], e['regions']) for e in result['selected_events'] if e['regions'])
    wide_rows = cross2 = cross3 = 0
    for oid, regions in blocks:
        cells = {c.id: c for c in by_id[oid].cells}
        for lines in regions.values():
            for line in lines:
                cs = [cells[i] for i in line['cell_ids']]
                cross2 += len({column(center(c)[0], 2) for c in cs}) > 1
                cross3 += len({column(center(c)[0], 3) for c in cs}) > 1
                xs = sorted(center(c)[0] for c in cs)
                wide_rows += bool(xs and xs[-1] - xs[0] >= .30)
    fallback = []
    duplicate = []
    for e in result['selected_events']:
        t = e['target']
        if t['kind'] == 'region':
            fallback.append(dict(index=e['index'], xy=e['xy'], page_kind=e['page_kind'],
                                 action_type=e['action_type'], new_region=location(e['xy'], 2)))
        if t['kind'] == 'ocr':
            cells = by_id[e['before']].cells
            selected = [c for c in cells if c.id in t['cell_ids']]
            alternatives = [c for c in cells if c.id not in t['cell_ids'] and any(
                text(c.text) == text(s.text) and region(center(c)[1]) == region(center(s)[1])
                and column(center(c)[0], 2) != column(center(s)[0], 2) for s in selected)]
            if alternatives:
                duplicate.append(dict(index=e['index'], target=t['text'], xy=e['xy'],
                                      alternative_cell_ids=[c.id for c in alternatives]))
    return dict(fallback_events=fallback, duplicate_target_events=duplicate,
                cross2_rows=cross2, cross3_rows=cross3, wide_rows=wide_rows,
                has_fallback=bool(fallback), has_duplicate_target=bool(duplicate),
                has_cross2=bool(cross2), has_wide_rows=bool(wide_rows),
                truncated=result['stats']['input_tokens'] > 4096,
                font_filtered=result['stats'].get('font_filtered_lines', 0) > 0)
