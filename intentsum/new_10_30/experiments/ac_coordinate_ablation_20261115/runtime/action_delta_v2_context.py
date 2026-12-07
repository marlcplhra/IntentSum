"""Natural-language screen updates, following new_10_30/sample_input.md.

All text comes from OCR. Positions decide local correspondence and targets;
neither goal labels nor native typed strings participate in input construction.
"""
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median


VERSION = 'action_delta_v2'
PREFIX = (
    'Infer the overall user intent from GUI actions and OCR text. '
    'TOP, MIDDLE, and BOTTOM refer to the upper, middle, and lower thirds of the screen. '
    'NONE means no OCR text is available in that region. '
    'Initial and new pages show all three regions. '
    'On the same page, only newly visible or updated text is shown. '
    'UNKNOWN_TRANSITION marks missing actions between observed screens.'
)
REGIONS = ('TOP', 'MIDDLE', 'BOTTOM')
NAMES = dict(click='TAP', input_text='TYPE', scroll='SCROLL', wait='WAIT',
             long_press='LONG_PRESS', keyboard_enter='PRESS_ENTER',
             navigate_back='PRESS_BACK', navigate_home='PRESS_HOME',
             open_app='OPEN_APP', status='TERMINATE', unknown_transition='UNKNOWN_TRANSITION')


@dataclass(frozen=True)
class Settings:
    position_tolerance: float = .02
    match_iou: float = .5
    target_radius: float = .06
    target_k: int = 2
    status_bar_height: float = .055
    line_center_tolerance: float = .45

    def __post_init__(self):
        for name in ('position_tolerance', 'target_radius', 'status_bar_height', 'line_center_tolerance'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite and between 0 and 1')
        if not math.isfinite(self.match_iou) or not 0 < self.match_iou <= 1:
            raise ValueError('match_iou must be between 0 (exclusive) and 1')
        if isinstance(self.target_k, bool) or not isinstance(self.target_k, int) or self.target_k < 1:
            raise ValueError('target_k must be a positive integer')

    @classmethod
    def from_env(cls):
        return cls(**{name: (int if name == 'target_k' else float)(os.environ['ACTION_DELTA_V2_' + name.upper()])
                      for name in cls.__dataclass_fields__ if 'ACTION_DELTA_V2_' + name.upper() in os.environ})


def configuration():
    directory = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ('action_delta_v2_context.py', 'action_delta_v2_cache.py',
                 'action_delta_data.py', 'action_delta_context.py', 'evidence_context.py',
                 'evidence_data.py', 'evidence_cache.py', 'gui_context.py',
                 'keyboard_filter.py', 'memgui3k_data.py', 'androidworld_data.py'):
        digest.update(name.encode())
        digest.update((directory / name).read_bytes())
    return dict(asdict(Settings.from_env()), version=VERSION, implementation_sha256=digest.hexdigest(),
                cross_line_merge=False, font_filter=False, budget_filter=False,
                source_length_limit=None, truncation_policy='none')


def text(value):
    return ' '.join(str(value).split())


def quote(value):
    # Human-readable quotes, including one literal backslash between target OCRs.
    return '"' + text(value).replace('"', '\\"') + '"'


def center(cell):
    x1, y1, x2, y2 = cell.bbox
    return (x1+x2)/2, (y1+y2)/2


def height(cell):
    return max(1e-8, cell.bbox[3]-cell.bbox[1])


def region(y):
    return REGIONS[min(2, max(0, int(y * 3)))]


def box_distance(cell, xy):
    x1, y1, x2, y2 = cell.bbox
    return math.hypot(max(x1-xy[0], 0, xy[0]-x2), max(y1-xy[1], 0, xy[1]-y2))


def iou(first, second):
    a, b = first.bbox, second.bbox
    overlap = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0, min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap/union if union > 0 else 0.


def nearby(first, second, settings):
    ax, ay = center(first)
    bx, by = center(second)
    # A toolbar can shift the whole list by more than one OCR text height.
    # Compare approximate screen positions directly, as in the handwritten format.
    local = (abs(ax-bx) <= settings.position_tolerance and
             abs(ay-by) <= settings.position_tolerance)
    return iou(first,second) >= settings.match_iou or local


def unchanged_pairs(before, after, settings):
    """One-to-one, same-text correspondences within a local spatial neighborhood."""
    candidates = []
    for i, a in enumerate(before):
        for j, b in enumerate(after):
            if text(a.text) == text(b.text) and nearby(a,b,settings):
                candidates.append((math.dist(center(a),center(b)), -iou(a,b), i,j))
    used_old, used_new, pairs = set(),set(),[]
    for _,_,i,j in sorted(candidates):
        if i not in used_old and j not in used_new:
            pairs.append((i,j))
            used_old.add(i); used_new.add(j)
    return sorted(pairs)


def body_anchor(first, second, settings):
    return first.bbox[3] > settings.status_bar_height and second.bbox[3] > settings.status_bar_height


def group_lines(cells, settings):
    """Join boxes on the same baseline only; never pair neighboring text rows."""
    rows = []
    for cell in sorted(cells, key=lambda c:(center(c)[1],c.bbox[0],c.id)):
        choices = []
        multiline = len(str(cell.text).splitlines()) > 1
        for index, row in enumerate(rows):
            if multiline or any(len(str(c.text).splitlines()) > 1 for c in row):
                continue
            # Compare against every member, preventing transitive row chaining.
            if all(abs(center(cell)[1]-center(c)[1]) <= settings.line_center_tolerance * min(height(cell),height(c))
                   and max(0,min(cell.bbox[3],c.bbox[3])-max(cell.bbox[1],c.bbox[1])) >= .5*min(height(cell),height(c))
                   for c in row):
                choices.append((abs(center(cell)[1]-median(center(c)[1] for c in row)),index))
        if choices:
            rows[min(choices)[1]].append(cell)
        else:
            rows.append([cell])
    output = []
    for row in rows:
        row.sort(key=lambda c:(c.bbox[0],c.id))
        bbox = [min(c.bbox[0] for c in row),min(c.bbox[1] for c in row),
                max(c.bbox[2] for c in row),max(c.bbox[3] for c in row)]
        # A rare multiline rec_texts entry also retains its original line breaks.
        values = str(row[0].text).splitlines() if len(row)==1 else [' '.join(text(c.text) for c in row)]
        for value in values:
            if text(value):
                output.append(dict(text=text(value),cell_ids=[c.id for c in row],bbox=bbox,
                                   region=region((bbox[1]+bbox[3])/2)))
    return sorted(output,key=lambda row:((row['bbox'][1]+row['bbox'][3])/2,row['bbox'][0],row['cell_ids']))


def target(cells, xy, settings):
    if xy is None or len(xy)!=2 or not all(math.isfinite(v) and 0<=v<=1 for v in xy):
        return dict(kind='none',rule='no_coordinates',cell_ids=[],text=None,region=None)
    contained = [c for c in cells if box_distance(c,xy)==0]
    if contained:
        candidates = [min(contained,key=lambda c:((c.bbox[2]-c.bbox[0])*(c.bbox[3]-c.bbox[1]),c.id))]
        rule = 'inside'
    else:
        candidates = [c for c in sorted(cells,key=lambda c:(box_distance(c,xy),c.id))
                      if box_distance(c,xy) <= settings.target_radius][:settings.target_k]
        rule = 'nearest'
    if not candidates:
        return dict(kind='region',rule='outside_radius',cell_ids=[],text=None,region=region(xy[1]))
    # Select by distance, then describe candidates in visual reading order.
    candidates.sort(key=lambda c:(center(c)[1],c.bbox[0],c.id))
    return dict(kind='ocr',rule=rule,cell_ids=[c.id for c in candidates],
                text=' \\ '.join(text(c.text) for c in candidates),region=None)


def compress_trajectory(observations, actions, token_count, settings=None):
    """Render the full approved format; token counts are reporting, never selection."""
    settings = settings or Settings.from_env()
    ordered = sorted(observations,key=lambda o:o.order)
    if not ordered:
        raise ValueError('action_delta_v2 requires at least one observed screen')
    by_id = {o.id:o for o in ordered}
    if len(by_id)!=len(ordered):
        raise ValueError('Observation IDs must be unique')
    positions = {o.id:i for i,o in enumerate(ordered)}
    shown = defaultdict(set)
    sections,events = [],[]

    def layout(obs, cells):
        lines=group_lines(cells,settings)
        for line in lines:
            shown[obs.id].update(line['cell_ids'])
        return {name:[line for line in lines if line['region']==name] for name in REGIONS}

    def emit(index, description, obs, cells, full):
        regions=layout(obs,cells)
        lines=[f'{index}. {description}']
        for name in REGIONS:
            if full or regions[name]:
                lines.append(name+':')
                lines.extend(quote(line['text']) for line in regions[name])
                if full and not regions[name]:
                    lines.append('NONE')
        sections.append('\n'.join(lines))
        return {name:value for name,value in regions.items() if full or value}

    first=ordered[0]
    initial=emit(0,'Initial screen:',first,first.cells,True)

    def transition(action_type, source_step, before, after, xy=None):
        index=len(events)+1
        grounding=target(before.cells,xy,settings) if action_type in {'click','long_press','input_text'} else dict(
            kind='none',rule='not_applicable',cell_ids=[],text=None,region=None)
        shown[before.id].update(grounding['cell_ids'])
        description=NAMES.get(action_type,action_type.upper())
        if grounding['kind']=='ocr':
            description+=' on '+quote(grounding['text'])
        elif grounding['kind']=='region':
            description+=' on '+grounding['region']
        event=dict(index=index,action_type=action_type,source_step=source_step,before=before.id,
                   after=after.id if after else None,xy=xy,target=grounding,matches=[],regions={})
        if after is None:
            event.update(page_kind='unobserved',reason='no_continuous_after_screen')
            sections.append(f'{index}. After {description}, the result is not observed.')
        else:
            pairs=unchanged_pairs(before.cells,after.cells,settings)
            anchors=[(i,j) for i,j in pairs if body_anchor(before.cells[i],after.cells[j],settings)]
            new_page=action_type=='scroll' or not anchors
            event.update(page_kind='new' if new_page else 'same',
                         reason='scroll' if action_type=='scroll' else 'no_body_anchor' if not anchors else 'unchanged_body_ocr',
                         matches=[dict(before_cell=before.cells[i].id,after_cell=after.cells[j].id,
                                       body_anchor=(i,j) in anchors) for i,j in pairs])
            matched={j for _,j in pairs}
            added=after.cells if new_page else [c for j,c in enumerate(after.cells) if j not in matched]
            if new_page:
                event['regions']=emit(index,f'After {description}, goes to a new page:',after,added,True)
            elif added:
                event['regions']=emit(index,f'After {description}, these are added:',after,added,False)
            else:
                sections.append(f'{index}. After {description}, no new text.')
        events.append(event)

    for action in sorted(actions,key=lambda a:(a.source_step,a.id)):
        before=by_id.get(action.before_obs_id)
        if before is None:
            raise ValueError(f'Action {action.id} has no observed before screen')
        position=positions[before.id]
        next_obs=ordered[position+1] if position+1<len(ordered) else None
        after=by_id.get(action.after_obs_id)
        continuous=after is not None and after is next_obs and after.source_step==before.source_step+1
        transition(action.action_type,action.source_step,before,after if continuous else None,action.xy)
        if not continuous and next_obs is not None:
            transition('unknown_transition',action.source_step,before,next_obs)
    prompt=PREFIX+'\n\n'+'\n\n'.join(sections)
    return dict(input_prompt=prompt,version=VERSION,options=asdict(settings),initial_regions=initial,
                selected_events=events,
                selected_pages=[dict(id=o.id,source_step=o.source_step,cell_ids=sorted(shown[o.id]))
                                for o in ordered if shown[o.id]],
                stats=dict(input_tokens=token_count(prompt),raw_observations=len(ordered),
                           raw_ocr_cells=sum(len(o.cells) for o in ordered),raw_actions=len(actions),
                           selected_events=len(events),selected_observations=sum(bool(shown[o.id]) for o in ordered),
                           new_pages=sum(e['page_kind']=='new' for e in events),
                           same_pages=sum(e['page_kind']=='same' for e in events),
                           unknown_transitions=sum(e['action_type']=='unknown_transition' for e in events),
                           font_filtered_facts=0,budget_filtered_facts=0,
                           source_length_limit=None,truncation_policy='none'),
                ocr_preprocessing=[dict(observation_id=o.id,keyboard_filter=o.keyboard_filter) for o in ordered])
