"""OCR-only action/transition representation with conservative correspondences.

No labels, UI trees, pixels, or generated action strings are consumed here.
Static equality is exact; scroll and change correspondences are logged rules.
"""

import json
import hashlib
import math
import os
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from statistics import median
from pathlib import Path

from evidence_context import OCRCell


VERSION = 'action_delta_v1'
PREFIX = (
    'Infer the overall user intent from GUI actions and OCR text. '
    'ADDED/REMOVED describe text entering/leaving the observation. '
    'CHANGED is a rule-matched text pair. UNKNOWN_TRANSITION marks missing actions.'
)
NAMES = dict(click='TAP', input_text='TYPE', scroll='SCROLL', wait='WAIT',
             long_press='LONG_PRESS', keyboard_enter='PRESS_ENTER',
             navigate_back='PRESS_BACK', navigate_home='PRESS_HOME',
             open_app='OPEN_APP', status='TERMINATE')
CODES = dict(click='T', input_text='I', scroll='S', wait='W', long_press='L',
             keyboard_enter='E', navigate_back='B', navigate_home='H',
             open_app='O', status='X', unknown_transition='G')


@dataclass(frozen=True)
class Settings:
    layout: str = 'reading'
    font_alpha: float = 0.7
    scroll_tolerance: float = 0.015
    target_radius: float = 0.04
    change_radius: float = 0.025

    def __post_init__(self):
        if self.layout not in {'reading', 'regions'}:
            raise ValueError('ACTION_DELTA_LAYOUT must be reading or regions')
        for name in ('font_alpha', 'scroll_tolerance', 'target_radius', 'change_radius'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')

    @classmethod
    def from_env(cls):
        return cls(
            layout=os.environ.get('ACTION_DELTA_LAYOUT', 'reading'),
            **{name: float(os.environ.get('ACTION_DELTA_' + name.upper(), default))
               for name, default in [('font_alpha', '0.7'), ('scroll_tolerance', '0.015'),
                                     ('target_radius', '0.04'), ('change_radius', '0.025')]},
        )


@dataclass
class Cell(OCRCell):
    polygon: tuple = ()
    line_height: float = 0.0


def configuration():
    """Record rule sources as well as knobs in checkpoint/inference identity."""
    directory = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ('action_delta_context.py', 'action_delta_data.py', 'action_delta_cache.py',
                 'evidence_context.py', 'evidence_data.py', 'gui_context.py',
                 'keyboard_filter.py', 'memgui3k_data.py', 'androidworld_data.py'):
        digest.update(name.encode())
        digest.update((directory / name).read_bytes())
    return dict(asdict(Settings.from_env()), implementation_sha256=digest.hexdigest())


def polygon_height(polygon, width, height):
    """Line side lengths in pixels / screenshot height, including narrow digits."""
    points = [(p[0] * width, p[1] * height) for p in polygon]
    return (math.dist(points[0], points[3]) + math.dist(points[1], points[2])) / (2 * height)


def key(cell):
    polygon = getattr(cell, 'polygon', ())
    return cell.text, tuple(tuple(p) for p in polygon) if polygon else cell.bbox


def center(cell):
    x1, y1, x2, y2 = cell.bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def height(cell):
    return getattr(cell, 'line_height', 0) or max(1e-8, cell.bbox[3] - cell.bbox[1])


def distance(cell, xy):
    x1, y1, x2, y2 = cell.bbox
    return math.hypot(max(x1 - xy[0], 0, xy[0] - x2),
                      max(y1 - xy[1], 0, xy[1] - y2))


def strict_matches(before, after):
    candidates = defaultdict(deque)
    for j, cell in enumerate(after):
        candidates[key(cell)].append(j)
    pairs = []
    for i, cell in enumerate(before):
        if candidates[key(cell)]:
            pairs.append((i, candidates[key(cell)].popleft()))
    return pairs


def adjacency(cells):
    """Nearest OCR neighbor per direction, with bounded gaps and aligned columns."""
    result = []
    for i, a in enumerate(cells):
        candidates = defaultdict(list)
        ax, ay = center(a)
        for j, b in enumerate(cells):
            if i == j:
                continue
            bx, by = center(b)
            overlap_y = max(0, min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1]))
            overlap_x = max(0, min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0]))
            typical = max(height(a), height(b))
            gap_x = max(0, max(a.bbox[0], b.bbox[0]) - min(a.bbox[2], b.bbox[2]))
            gap_y = max(0, max(a.bbox[1], b.bbox[1]) - min(a.bbox[3], b.bbox[3]))
            if overlap_y >= 0.5 * min(height(a), height(b)) and gap_x <= 3 * typical:
                candidates['right' if bx > ax else 'left'].append((math.dist((ax, ay), (bx, by)), j))
            aw, bw = a.bbox[2] - a.bbox[0], b.bbox[2] - b.bbox[0]
            if overlap_x >= 0.5 * min(aw, bw) and gap_y <= 3 * typical:
                candidates['down' if by > ay else 'up'].append((math.dist((ax, ay), (bx, by)), j))
        result.append({min(values)[1] for values in candidates.values()})
    return result


def neighborhood(graph, index):
    values = {index} | graph[index]
    for neighbor in tuple(values):
        values.update(graph[neighbor])
    return sorted(values)


def scroll_matches(before, after, tolerance):
    """Require a whole two-hop neighborhood and unique translated correspondence.

    Even zero-displacement matches need neighborhood support: identical Add
    buttons at the same coordinates can belong to different scrolling cards.
    """
    old_graph, new_graph = adjacency(before), adjacency(after)
    old_local = [neighborhood(old_graph, i) for i in range(len(before))]
    new_local = [neighborhood(new_graph, j) for j in range(len(after))]
    by_signature = defaultdict(list)
    for j, local in enumerate(new_local):
        if len(local) >= 2:
            signature = (after[j].text, tuple(sorted(after[k].text for k in local)))
            by_signature[signature].append(j)
    candidates = defaultdict(list)
    reverse = defaultdict(list)
    for i, local in enumerate(old_local):
        if len(local) < 2:
            continue
        signature = (before[i].text, tuple(sorted(before[k].text for k in local)))
        ox, oy = center(before[i])
        for j in by_signature[signature]:
            nx, ny = center(after[j])
            dx, dy = nx - ox, ny - oy
            used = set()
            valid = True
            for k in local:
                x, y = center(before[k])
                choices = [n for n in new_local[j] if n not in used and after[n].text == before[k].text
                           and math.dist(center(after[n]), (x + dx, y + dy)) <= tolerance]
                if len(choices) != 1:
                    valid = False
                    break
                used.add(choices[0])
            if valid:
                candidates[i].append(j)
                reverse[j].append(i)
    return [(i, values[0]) for i, values in candidates.items()
            if len(values) == 1 and len(reverse[values[0]]) == 1]


def ground_target(cells, xy, radius):
    if xy is None or not cells:
        return None, 'unknown'
    inside = [i for i, cell in enumerate(cells) if distance(cell, xy) == 0]
    if inside:
        chosen = min(inside, key=lambda i: (
            (cells[i].bbox[2] - cells[i].bbox[0]) * (cells[i].bbox[3] - cells[i].bbox[1]), i))
        return chosen, 'exact'
    choices = sorted((distance(cell, xy), i) for i, cell in enumerate(cells))
    if choices[0][0] > radius:
        return None, 'unknown'
    if len(choices) > 1 and choices[1][0] - choices[0][0] < 0.005:
        return None, 'unknown'
    return choices[0][1], 'nearby'


def changed_matches(before, after, pairs, old_graph, new_graph, radius):
    used_old, used_new = {i for i, _ in pairs}, {j for _, j in pairs}
    candidates, reverse, contexts = defaultdict(list), defaultdict(list), {}
    for i, old in enumerate(before):
        if i in used_old:
            continue
        for j, new in enumerate(after):
            if j in used_new or old.text == new.text:
                continue
            anchors = [(a, b) for a, b in pairs if a in old_graph[i] and b in new_graph[j]]
            if not anchors:
                continue
            # An unchanged nearby label binds a unique old/new value.  Horizontal
            # width may change as a value grows; compare left edge and center y.
            gap = math.hypot(old.bbox[0] - new.bbox[0], center(old)[1] - center(new)[1])
            if gap > radius:
                continue
            candidates[i].append(j)
            reverse[j].append(i)
            contexts[i, j] = anchors
    return [(i, values[0], contexts[i, values[0]]) for i, values in candidates.items()
            if len(values) == 1 and len(reverse[values[0]]) == 1]


@dataclass
class Fact:
    id: str
    section: int  # -1 initial, len(events) final
    kind: str
    refs: list
    priority: int
    protected: bool = False
    context: list = field(default_factory=list)
    qualifier: str = ''


def compress_trajectory(observations, actions, token_count, token_budget=2048, settings=None):
    settings = settings or Settings()
    if not observations:
        raise ValueError('action_delta requires observations')
    ordered = sorted(observations, key=lambda o: o.order)
    by_id = {o.id: o for o in ordered}
    if len(by_id) != len(ordered):
        raise ValueError('Observation IDs must be unique')
    positions = {o.id: i for i, o in enumerate(ordered)}
    graphs = {o.id: adjacency(o.cells) for o in ordered}
    facts, events = [], []
    anchor = None

    def add(section, kind, refs, priority, protected=False, context=(), qualifier=''):
        facts.append(Fact(f'f{len(facts)}', section, kind, list(refs), priority,
                          protected, list(context), qualifier))

    def local_refs(obs, index):
        return [(obs.id, n) for n in sorted(graphs[obs.id][index],
                key=lambda n: (math.dist(center(obs.cells[index]), center(obs.cells[n])), n))[:2]]

    def delta(before, after, section, action_type, target_refs):
        record = events[section]
        if not before.cells or not after.cells:
            record['state'] = 'OCR_EMPTY'
            return
        pairs = (scroll_matches(before.cells, after.cells, settings.scroll_tolerance)
                 if action_type == 'scroll' else strict_matches(before.cells, after.cells))
        record['matches'] = [{'before_cell': before.cells[i].id, 'after_cell': after.cells[j].id,
                              'rule': 'scroll_neighborhood' if action_type == 'scroll' else 'strict'}
                             for i, j in pairs]
        old_used, new_used = {i for i, _ in pairs}, {j for _, j in pairs}
        if len(pairs) == len(before.cells) == len(after.cells):
            record['state'] = 'NO_OBSERVED_TEXT_CHANGE'
            return
        if not pairs and action_type != 'scroll':
            record['state'] = 'RESET_VIEW'
            for j in range(len(after.cells)):
                add(section, 'VIEW', [(after.id, j)], 55)
            return
        record['state'] = 'DELTA'
        changed = []
        if action_type not in {'scroll', 'unknown_transition'}:
            changed = changed_matches(before.cells, after.cells, pairs,
                                      graphs[before.id], graphs[after.id], settings.change_radius)
        for i, j, anchors in changed:
            add(section, 'CHANGED', [(before.id, i), (after.id, j)], 95, True,
                [(before.id, a) for a, _ in anchors[:2]])
            old_used.add(i)
            new_used.add(j)
        for obs, used, kind in [(before, old_used, 'REMOVED'), (after, new_used, 'ADDED')]:
            for i in range(len(obs.cells)):
                if i in used:
                    continue
                near_target = any(distance(obs.cells[i], xy) <= settings.target_radius
                                  for xy in target_refs)
                add(section, kind, [(obs.id, i)], 85 if near_target else 55,
                    near_target, local_refs(obs, i) if near_target else ())

    for action in sorted(actions, key=lambda a: (a.source_step, a.id)):
        before = by_id.get(action.before_obs_id)
        if before is None:
            raise ValueError(f'Action {action.id} has no observed before screen')
        index = positions[before.id]
        next_obs = ordered[index + 1] if index + 1 < len(ordered) else None
        after = by_id.get(action.after_obs_id)
        continuous = (after is not None and next_obs is after
                      and after.source_step == before.source_step + 1)
        xy, inherited = action.xy, False
        if action.action_type == 'input_text' and xy is None and anchor is not None:
            old_cell, old_xy = anchor
            matches = [i for i, cell in enumerate(before.cells) if key(cell) == key(old_cell)]
            if len(matches) == 1:
                xy, inherited = center(before.cells[matches[0]]), True
        target, confidence = (ground_target(before.cells, xy, settings.target_radius)
                              if action.action_type in {'click', 'long_press', 'input_text'}
                              else (None, 'not_applicable'))
        if inherited and target is not None:
            confidence = 'previous_tap'
        section = len(events)
        events.append(dict(
            id=f'e{section}', source_step=action.source_step, action_type=action.action_type,
            before=before.id, after=after.id if continuous else None, xy=xy,
            target_cell=before.cells[target].id if target is not None else None,
            target_confidence=confidence, state='UNOBSERVED', matches=[],
        ))
        if target is not None:
            add(section, 'TARGET', [(before.id, target)], 100, True,
                local_refs(before, target), confidence)
        if action.action_type in {'click', 'long_press'}:
            anchor = (before.cells[target], xy) if target is not None else None
        if action.action_type in {'navigate_back', 'navigate_home', 'open_app', 'scroll'}:
            anchor = None
        if continuous:
            delta(before, after, section, action.action_type, [xy] if xy else [])
            if events[section]['state'] in {'RESET_VIEW', 'OCR_EMPTY'}:
                anchor = None
        elif next_obs is not None:
            unknown_section = len(events)
            events.append(dict(id=f'e{unknown_section}', source_step=action.source_step,
                               end_step=next_obs.source_step, action_type='unknown_transition',
                               before=before.id, after=next_obs.id, xy=None,
                               target_cell=None, target_confidence='not_applicable',
                               state='UNOBSERVED', matches=[]))
            delta(before, next_obs, unknown_section, 'unknown_transition', [])
            anchor = None

    final_section = len(events)
    referenced = {ref for fact in facts if fact.protected for ref in fact.refs + fact.context}
    # Carry importance along observed correspondences, never by a global text
    # set: identical prices/names on different cards have different provenance.
    links = defaultdict(set)
    cell_indices = {o.id: {cell.id: i for i, cell in enumerate(o.cells)} for o in ordered}
    for event in events:
        for match in event['matches']:
            a = event['before'], cell_indices[event['before']][match['before_cell']]
            b = event['after'], cell_indices[event['after']][match['after_cell']]
            links[a].add(b)
            links[b].add(a)
    for fact in facts:
        if fact.kind == 'CHANGED':
            a, b = fact.refs
            links[a].add(b)
            links[b].add(a)
    queue = deque(referenced)
    while queue:
        for ref in links[queue.popleft()]:
            if ref not in referenced:
                referenced.add(ref)
                queue.append(ref)
    for section, obs, kind, priority in [(-1, ordered[0], 'INITIAL', 45),
                                          (final_section, ordered[-1], 'FINAL', 80)]:
        for i, cell in enumerate(obs.cells):
            protected = (obs.id, i) in referenced
            add(section, kind, [(obs.id, i)], priority + (10 if protected else 0), protected)

    def quote(ref):
        o, i = ref
        return json.dumps(by_id[o].cells[i].text, ensure_ascii=False)

    def render_group(kind, refs):
        groups = defaultdict(list)
        for ref in refs:
            obs_id, i = ref
            cell = by_id[obs_id].cells[i]
            region = ('TOP' if center(cell)[1] < 1 / 3 else
                      'MIDDLE' if center(cell)[1] < 2 / 3 else 'BOTTOM')
            groups[region if settings.layout == 'regions' else ''].append(ref)
        lines = []
        for region in ('', 'TOP', 'MIDDLE', 'BOTTOM'):
            values = groups.get(region, [])
            values.sort(key=lambda ref: (center(by_id[ref[0]].cells[ref[1]])[1],
                                          by_id[ref[0]].cells[ref[1]].bbox[0], ref))
            # Rows preserve vertical order; substantial column gaps remain delimited.
            rows = []
            for ref in values:
                cell = by_id[ref[0]].cells[ref[1]]
                if not rows or abs(center(cell)[1] - center(by_id[rows[-1][0][0]].cells[rows[-1][0][1]])[1]) > 0.4 * height(cell):
                    rows.append([])
                rows[-1].append(ref)
            for row in rows:
                row.sort(key=lambda ref: by_id[ref[0]].cells[ref[1]].bbox[0])
                lines.append(f'{kind}{" " + region if region else ""}: ' + ' | '.join(quote(ref) for ref in row))
        return lines

    compact = False

    def render(selected, event_list=None):
        grouped = defaultdict(list)
        for fact in selected:
            grouped[fact.section].append(fact)
        lines = [PREFIX]
        if compact:
            used_types = sorted({e['action_type'] for e in events})
            lines.append('Codes: ' + '; '.join(
                CODES.get(t, t.upper()) + '=' + NAMES.get(t, t.upper()) for t in used_types)
                + '. State flags: = same OCR; ! reset view; ? unobserved outcome.')
        lines.append(f'INITIAL_VIEW {ordered[0].id}')
        if not ordered[0].cells:
            lines.append('OCR_EMPTY')

        def emit(section):
            regular = defaultdict(list)
            for fact in sorted(grouped.get(section, []), key=lambda f: (-f.priority, f.id)):
                if fact.kind in {'CHANGED', 'TARGET'}:
                    value = (' -> '.join(quote(r) for r in fact.refs) if fact.kind == 'CHANGED'
                             else quote(fact.refs[0]) + f' [{fact.qualifier}]')
                    context = ' | '.join(quote(r) for r in fact.context)
                    lines.append(f'{fact.kind}: {value}' + (f'; CONTEXT: {context}' if context else ''))
                else:
                    regular[fact.kind].extend(fact.refs)
                    if fact.context:
                        lines.extend(render_group('CONTEXT', fact.context))
            for kind, refs in regular.items():
                lines.extend(render_group(kind, refs))

        emit(-1)
        for event in events if event_list is None else event_list:
            section = int(event['id'][1:])
            name = NAMES.get(event['action_type'], event['action_type'].upper())
            suffix = f"->{event['end_step']}" if 'end_step' in event else ''
            repeat = f" x{event['repeat_count']} steps={event['source_steps']}" if 'repeat_count' in event else ''
            if compact:
                flag = {'NO_OBSERVED_TEXT_CHANGE': '=', 'RESET_VIEW': '!', 'UNOBSERVED': '?',
                        'OCR_EMPTY': ' OCR_EMPTY'}.get(event['state'], '')
                lines.append(f"{event['source_step']}{suffix}:{CODES.get(event['action_type'], name)}{flag}{repeat}")
            else:
                lines.append(f"E{section}@{event['source_step']}{suffix} {name}{repeat}")
            if event['target_confidence'] == 'unknown':
                point = event['xy']
                lines.append('TARGET=UNKNOWN' + (f' xy=({point[0]:.3f},{point[1]:.3f})' if point else ''))
            if not compact and event['state'] != 'DELTA':
                lines.append(event['state'])
            emit(section)
        lines.append(f'TRACE_END; FINAL_VIEW {ordered[-1].id}')
        if not ordered[-1].cells:
            lines.append('OCR_EMPTY')
        emit(final_section)
        return '\n'.join(lines)

    # Only repeated target-free, text-unchanged actions may fold if necessary.
    rendered_events = events
    base_tokens = token_count(render([], rendered_events))
    if base_tokens > int(token_budget * 0.6):
        compact = True
        base_tokens = token_count(render([], rendered_events))
    if base_tokens > token_budget:
        rendered_events = []
        for event in events:
            previous = rendered_events[-1] if rendered_events else None
            fold = (previous is not None and event['state'] == previous['state'] == 'NO_OBSERVED_TEXT_CHANGE'
                    and event['target_cell'] is None and previous['target_cell'] is None
                    and event['action_type'] == previous['action_type']
                    and event['xy'] == previous['xy'] and event['source_step'] == previous.get('last_step', previous['source_step']) + 1)
            if fold:
                previous['repeat_count'] = previous.get('repeat_count', 1) + 1
                previous['last_step'] = event['source_step']
                previous['source_steps'] = f"{previous['source_step']}..{event['source_step']}"
            else:
                rendered_events.append(dict(event))
        base_tokens = token_count(render([], rendered_events))
    if token_budget <= 0 or base_tokens > token_budget:
        raise ValueError(f'action_delta budget {token_budget} cannot fit action skeleton ({base_tokens} tokens)')

    font_dropped, candidates = [], []
    medians = {o.id: median(height(c) for c in o.cells) if o.cells else 0 for o in ordered}
    for fact in facts:
        small = all(height(by_id[o].cells[i]) < settings.font_alpha * medians[o] for o, i in fact.refs)
        if small and not fact.protected:
            font_dropped.append(fact.id)
        else:
            candidates.append(fact)
    # Distribute one useful fact per section before filling globally by priority.
    ranked = sorted(candidates, key=lambda f: (-f.priority,
                    -max(height(by_id[o].cells[i]) for o, i in f.refs), -f.section, f.id))
    firsts, seen_sections = [], set()
    for fact in ranked:
        if fact.section not in seen_sections:
            firsts.append(fact)
            seen_sections.add(fact.section)
    selected, selected_ids = [], set()
    for fact in firsts + ranked:
        if fact.id in selected_ids:
            continue
        proposed = selected + [fact]
        if token_count(render(proposed, rendered_events)) <= token_budget:
            selected.append(fact)
            selected_ids.add(fact.id)
    prompt = render(selected, rendered_events)

    def source(ref):
        o, i = ref
        cell = by_id[o].cells[i]
        return dict(observation_id=o, cell_id=cell.id, text=cell.text,
                    bbox=cell.bbox, polygon=getattr(cell, 'polygon', ()), line_height=height(cell))

    pages = defaultdict(set)
    for fact in selected:
        for obs_id, i in fact.refs + fact.context:
            pages[obs_id].add(i)
    return dict(
        input_prompt=prompt, version=VERSION, options=asdict(settings),
        stats=dict(raw_observations=len(ordered), raw_ocr_cells=sum(len(o.cells) for o in ordered),
                   candidate_events=len(events), selected_events=len(rendered_events),
                   unknown_transitions=sum(e['action_type'] == 'unknown_transition' for e in events),
                   input_tokens=token_count(prompt), skeleton_tokens=base_tokens,
                   skeleton_style='compact' if compact else 'verbose',
                   candidate_facts=len(facts), selected_facts=len(selected),
                   font_filtered_facts=len(font_dropped), budget_filtered_facts=len(candidates)-len(selected),
                   selected_observations=len(pages), trace_end_selected=True),
        selected_pages=[dict(id=o.id, source_step=o.source_step,
                             cell_ids=[o.cells[i].id for i in sorted(pages[o.id])])
                        for o in ordered if o.id in pages],
        selected_events=events,
        facts=[dict(id=f.id, section=f.section, kind=f.kind, priority=f.priority,
                    protected=f.protected, qualifier=f.qualifier,
                    sources=[source(r) for r in f.refs], context=[source(r) for r in f.context],
                    status='selected' if f.id in selected_ids else
                    'font_filtered' if f.id in font_dropped else 'budget_filtered') for f in facts],
        ocr_preprocessing=[dict(observation_id=o.id, keyboard_filter=o.keyboard_filter) for o in ordered],
    )
