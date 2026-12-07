"""Nearby-first top1 targets; no repeated final OCR snapshot or font filtering."""
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from action_delta_v2_context import (
    PREFIX, REGIONS, NAMES, Settings as V2Settings, box_distance, region, text,
    quote, group_lines, unchanged_pairs, body_anchor,
)
from action_delta_v3_context import configuration as v3_configuration
from action_delta_v3_font import FontSettings


VERSION = 'action_delta_v4'
TRUNCATION_POLICY = 'preserve_prefix_keep_tail'


@dataclass(frozen=True)
class Settings(V2Settings):
    target_k: int = 1
    near_radius: float = .02

    def __post_init__(self):
        super().__post_init__()
        if self.target_k != 1:
            raise ValueError('action_delta_v4 always selects exactly one target (target_k=1)')
        if not math.isfinite(self.near_radius) or not 0 <= self.near_radius <= self.target_radius:
            raise ValueError('near_radius must be finite and between 0 and target_radius')

    @classmethod
    def from_env(cls):
        return cls(**{name: (int if name == 'target_k' else float)(os.environ['ACTION_DELTA_V4_' + name.upper()])
                      for name in cls.__dataclass_fields__ if 'ACTION_DELTA_V4_' + name.upper() in os.environ})


def configuration():
    result = v3_configuration()
    digest = hashlib.sha256(result['implementation_sha256'].encode())
    for name in ('action_delta_v4_context.py', 'action_delta_v4_data.py', 'action_delta_v4_cache.py',
                 'OCRTextGUITrajectoryDataset.py'):
        digest.update(name.encode())
        digest.update((Path(__file__).parent / name).read_bytes())
    result.update(asdict(Settings.from_env()))
    result.update(version=VERSION, implementation_sha256=digest.hexdigest(),
                  revision='nearby_first_no_final_screen_no_font',
                  target_policy='inside_then_nearby_then_same_row_then_nearest_top1',
                  same_row_policy='bbox_y_min <= action_y <= bbox_y_max; no horizontal distance limit',
                  final_screen_policy='no_extra_snapshot; retain_per_action_deltas',
                  font_filter=asdict(FontSettings(mode='off')), font_filter_unit='disabled',
                  typed_text_source='native_input_text_action_only',
                  action_region_policy='native_coordinates_only; upper_middle_lower_thirds',
                  new_page_header='a new page appears:')
    return result


def valid_xy(xy):
    return xy is not None and len(xy) == 2 and all(math.isfinite(v) and 0 <= v <= 1 for v in xy)


def target(cells, xy, settings):
    if not valid_xy(xy):
        return dict(kind='none', rule='no_coordinates', cell_ids=[], text=None, region=None)
    area = region(xy[1])
    contained = [c for c in cells if box_distance(c, xy) == 0]
    if contained:
        chosen = min(contained, key=lambda c: ((c.bbox[2]-c.bbox[0])*(c.bbox[3]-c.bbox[1]), c.id))
        rule = 'inside'
    else:
        nearby = [c for c in cells if box_distance(c, xy) <= settings.near_radius]
        same_row = [c for c in cells if c.bbox[1] <= xy[1] <= c.bbox[3]]
        candidates = nearby or same_row or [c for c in cells if box_distance(c, xy) <= settings.target_radius]
        if not candidates:
            return dict(kind='region', rule='outside_radius', cell_ids=[], text=None, region=area)
        # Distances are to box edges, not centers. Ties use stable OCR IDs;
        # never concatenate multiple boxes into the target.
        chosen = min(candidates, key=lambda c: (box_distance(c, xy), c.id))
        rule = 'nearby' if nearby else 'same_row' if same_row else 'nearest'
    return dict(kind='ocr', rule=rule, cell_ids=[chosen.id], text=text(chosen.text), region=area)


def describe_action(action_type, xy, grounding, typed_text=None):
    description = NAMES.get(action_type, action_type.upper())
    if action_type == 'input_text' and isinstance(typed_text, str):
        # Preserve literal whitespace, quotes and backslashes on one header line.
        description += ' ' + json.dumps(typed_text, ensure_ascii=False)
    if grounding['kind'] == 'ocr':
        description += ' on ' + quote(grounding['text'])
    if valid_xy(xy):
        description += ' in the ' + region(xy[1]) + ' region'
    return description


def compress_trajectory(observations, actions, token_count, settings=None, font_settings=None, token_budget=None):
    if font_settings is not None and font_settings.mode != 'off':
        raise ValueError('This action_delta_v4 revision disables font filtering; use mode="off"')
    settings = settings or Settings.from_env()
    result = render_unfiltered(observations, actions, token_count, settings)
    result['font_filter'] = dict(**asdict(FontSettings(mode='off')), enabled=False,
                                 token_budget=token_budget, rows=[], screen_references={})
    result['stats'].update(input_tokens_before_font_filter=result['stats']['input_tokens'],
                           font_filtered_lines=0, font_filter_enabled=False,
                           font_filter_token_budget=token_budget)
    return result


def render_unfiltered(observations, actions, token_count, settings=None):
    """Render the full approved format; token counts are reporting, never selection."""
    settings = settings or Settings.from_env()
    ordered = sorted(observations,key=lambda o:o.order)
    if not ordered:
        raise ValueError('action_delta_v4 requires at least one observed screen')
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

    def transition(action_type, source_step, before, after, xy=None, typed_text=None):
        index=len(events)+1
        grounding=target(before.cells,xy,settings) if action_type in {'click','long_press','input_text'} else dict(
            kind='none',rule='not_applicable',cell_ids=[],text=None,region=None)
        shown[before.id].update(grounding['cell_ids'])
        description=describe_action(action_type,xy,grounding,typed_text)
        event=dict(index=index,action_type=action_type,source_step=source_step,before=before.id,
                   after=after.id if after else None,xy=xy,target=grounding,typed_text=typed_text,
                   action_region=region(xy[1]) if valid_xy(xy) else None,matches=[],regions={})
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
                event['regions']=emit(index,f'After {description}, a new page appears:',after,added,True)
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
        transition(action.action_type,action.source_step,before,after if continuous else None,action.xy,
                   getattr(action,'typed_text',None) if action.action_type=='input_text' else None)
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
