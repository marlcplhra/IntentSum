"""Behavioral contracts for the approved natural-language input format."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from action_delta_v2_context import PREFIX, Settings, compress_trajectory, group_lines, target, unchanged_pairs
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from test_action_delta import cell, obs, action, count, Tokenizer


class NaturalInputTests(unittest.TestCase):
    def build(self, before, after, action_type='click', xy=None, **settings):
        return compress_trajectory([obs('o0',0,before),obs('o1',1,after)],
                                   [action(action_type,0,'o0','o1',xy)],count,Settings(**settings))

    def test_initial_full_layout_keeps_small_text_and_empty_regions(self):
        result=compress_trajectory([obs('o0',0,[cell(0,'Heading',y=.1,h=.08),
                                              cell(1,'tiny but important',y=.8,h=.003)])],[],count)
        body=result['input_prompt'].split('\n\n',1)[1]
        self.assertEqual(body,'0. Initial screen:\nTOP:\n"Heading"\nMIDDLE:\nNONE\nBOTTOM:\n"tiny but important"')
        self.assertEqual(result['stats']['font_filtered_facts'],0)
        self.assertNotIn('FINAL_VIEW',body)
        self.assertTrue(result['input_prompt'].startswith(PREFIX+'\n\n'))

    def test_jitter_and_whitespace_are_unchanged(self):
        result=self.build([cell(0,'Search  here',x=.1,y=.2)],
                          [cell(9,' Search here ',x=.102,y=.201)])
        self.assertEqual(result['selected_events'][0]['page_kind'],'same')
        self.assertTrue(result['input_prompt'].endswith('1. After TAP, no new text.'))

    def test_same_page_only_shows_new_or_updated_parts(self):
        result=self.build([cell(0,'Heading',y=.1),cell(1,'1 selected',y=.2),cell(2,'Footer',y=.8)],
                          [cell(0,'Heading',y=.1),cell(1,'2 selected',y=.2),cell(2,'Footer',y=.8)])
        step=result['input_prompt'].split('\n\n')[-1]
        self.assertEqual(step,'1. After TAP, these are added:\nTOP:\n"2 selected"')
        self.assertNotIn('1 selected',step)
        self.assertNotIn('BOTTOM',step)

    def test_small_page_shift_can_exceed_text_height_without_repeating_the_page(self):
        before=[cell(0,'Recording',y=.24,h=.017),cell(1,'00:58',y=.27,h=.015)]
        after=[cell(9,'Recording',y=.2265,h=.017),cell(8,'00:58',y=.2565,h=.015),
               cell(7,'1 selected',y=.1)]
        result=self.build(before,after)
        step=result['input_prompt'].split('\n\n')[-1]
        self.assertEqual(step,'1. After TAP, these are added:\nTOP:\n"1 selected"')

    def test_any_body_anchor_is_enough_and_empty_regions_are_omitted(self):
        result=self.build([cell(0,'Anchor',y=.15),cell(1,'Old',y=.5)],
                          [cell(0,'Anchor',y=.15),cell(1,'New',y=.8)])
        self.assertEqual(result['selected_events'][0]['page_kind'],'same')
        self.assertTrue(result['input_prompt'].endswith('BOTTOM:\n"New"'))

    def test_only_deletions_do_not_claim_no_visible_change(self):
        result=self.build([cell(0,'Anchor'),cell(1,'Removed',y=.5)],[cell(0,'Anchor')])
        self.assertTrue(result['input_prompt'].endswith('After TAP, no new text.'))
        self.assertNotIn('REMOVED:',result['input_prompt'])

    def test_status_bar_cannot_make_different_pages_the_same(self):
        result=self.build([cell(0,'100%',y=.01,h=.01),cell(1,'Old',y=.2)],
                          [cell(0,'100%',y=.01,h=.01),cell(1,'New',y=.2)])
        event=result['selected_events'][0]
        self.assertEqual(event['page_kind'],'new')
        self.assertEqual(set(event['regions']),{'TOP','MIDDLE','BOTTOM'})
        self.assertEqual(event['reason'],'no_body_anchor')

    def test_all_text_changed_at_same_coordinates_is_a_new_page(self):
        result=self.build([cell(0,'A')],[cell(0,'B')])
        self.assertIn('After TAP, goes to a new page:',result['input_prompt'])
        self.assertTrue(result['input_prompt'].endswith('MIDDLE:\nNONE\nBOTTOM:\nNONE'))

    def test_scroll_is_always_a_full_page_even_when_nothing_moved(self):
        result=self.build([cell(0,'Anchor')],[cell(0,'Anchor')],action_type='scroll')
        self.assertEqual(result['selected_events'][0]['page_kind'],'new')
        self.assertEqual(result['selected_events'][0]['reason'],'scroll')
        self.assertEqual(result['input_prompt'].count('"Anchor"'),2)

    def test_matching_is_one_to_one_and_local_not_global_text_dedup(self):
        a=[cell(0,'12.90',y=.2)]
        b=[cell(3,'12.90',y=.2),cell(4,'12.90',y=.6)]
        self.assertEqual(unchanged_pairs(a,b,Settings()),[(0,0)])
        result=self.build(a,b)
        self.assertEqual(result['selected_events'][0]['regions']['MIDDLE'][0]['text'],'12.90')

    def test_only_same_line_boxes_merge_with_spaces(self):
        cells=[cell(2,'price',x=.3,y=.2),cell(0,'Item',x=.1,y=.2),cell(1,'next row',x=.1,y=.24)]
        self.assertEqual([r['text'] for r in group_lines(cells,Settings())],['Item price','next row'])

    def test_lines_cannot_merge_transitively(self):
        cells=[cell(i,str(i),x=.1+i*.2,y=.2+i*.01,h=.03) for i in range(3)]
        self.assertEqual([r['text'] for r in group_lines(cells,Settings())],['0 1','2'])

    def test_multiline_ocr_entry_retains_line_breaks(self):
        lines=group_lines([cell(0,'first\nsecond')],Settings())
        self.assertEqual([r['text'] for r in lines],['first','second'])

    def test_containing_box_has_priority_over_k_neighbors(self):
        cells=[cell(0,'inside'),cell(1,'nearby',x=.3)]
        grounding=target(cells,(.15,.21),Settings(target_k=2))
        self.assertEqual(grounding['cell_ids'],[0])
        self.assertEqual(grounding['rule'],'inside')

    def test_overlapping_containing_boxes_choose_smallest(self):
        cells=[cell(0,'large',w=.4,h=.2),cell(1,'small',w=.1,h=.02)]
        self.assertEqual(target(cells,(.15,.21),Settings())['cell_ids'],[1])

    def test_nearest_targets_use_one_literal_backslash(self):
        cells=[cell(0,'title',x=.1,y=.2),cell(1,'detail',x=.1,y=.25)]
        result=self.build(cells,cells,xy=(.16,.24))
        self.assertIn('After TAP on "title \\ detail", no new text.',result['input_prompt'])
        self.assertNotIn('title \\\\ detail',result['input_prompt'])

    def test_each_neighbor_must_satisfy_maximum_distance(self):
        cells=[cell(0,'near',y=.2),cell(1,'far',y=.8)]
        self.assertEqual(target(cells,(.16,.24),Settings(target_radius=.03))['cell_ids'],[0])

    def test_far_click_uses_vertical_region_without_coordinates(self):
        result=self.build([cell(0,'top',y=.1)],[cell(0,'top',y=.1)],xy=(.9,.5))
        self.assertIn('After TAP on MIDDLE, no new text.',result['input_prompt'])
        self.assertNotIn('TARGET=UNKNOWN',result['input_prompt'])
        self.assertNotIn('xy=',result['input_prompt'])

    def test_type_without_coordinates_is_bare_type(self):
        result=self.build([cell(0,'Input')],[cell(0,'Visible typed value')],action_type='input_text')
        self.assertIn('After TYPE, goes to a new page:',result['input_prompt'])
        self.assertNotIn('TYPE on',result['input_prompt'])

    def test_missing_actions_insert_an_unknown_transition_and_keep_numbering(self):
        observations=[obs('o0',0,[cell(0,'A')]),obs('o3',3,[cell(0,'B')])]
        result=compress_trajectory(observations,[action('click',0,'o0',None,(.15,.21))],count)
        self.assertIn('1. After TAP on "A", the result is not observed.',result['input_prompt'])
        self.assertIn('2. After UNKNOWN_TRANSITION, goes to a new page:',result['input_prompt'])
        self.assertEqual(result['stats']['unknown_transitions'],1)

    def test_last_action_without_after_frame_does_not_invent_no_change(self):
        result=compress_trajectory([obs('o0',0,[cell(0,'A')])],[action('wait',0,'o0')],count)
        self.assertTrue(result['input_prompt'].endswith('After WAIT, the result is not observed.'))

    def test_settings_validate_numbers(self):
        for kwargs in [dict(target_k=0),dict(target_k=1.5),dict(position_tolerance=float('nan')),
                       dict(match_iou=0),dict(target_radius=-1)]:
            with self.assertRaises(ValueError):Settings(**kwargs)


def fixture(root, mode, name='ep'):
    episode=root/'data/train'/('general/'+name if mode=='aitz' else name)
    episode.mkdir(parents=True)
    ocr=root/'ocr'/('general/'+name if mode=='aitz' else name)
    ocr.mkdir(parents=True)
    for i in range(2):
        Image.new('RGB',(200,400),'white').save(episode/f'{name}_{i}.png')
        (ocr/f'{name}_{i}_res.json').write_text(json.dumps(dict(
            rec_texts=['VISIBLE','Before' if i==0 else 'After','second row'],rec_scores=[1.,1.,1.],
            rec_polys=[[[20,80],[70,80],[70,100],[20,100]],[[80,80],[150,80],[150,100],[80,100]],
                       [[20,115],[150,115],[150,135],[20,135]]])))
    if mode=='memgui3k':
        (episode/'input.json').write_text(json.dumps(dict(image_root=str(episode),trajectory=[
            dict(step=i,screenshot=f'{name}_{i}.png',action=dict(action_type='input_text',text='TYPED_SECRET')) for i in range(2)])))
        (episode/'label.json').write_text(json.dumps(dict(goal='GOLD_SECRET',terminal_status='success',evaluation_decision=1)))
    else:
        records=[dict(step_id=i,instruction='GOLD_SECRET',cleaned_intent='App; GOLD_SECRET',
                      step_instruction='STEP_SECRET',coat_action_think='COT_SECRET',
                      image_path=('general/' if mode=='aitz' else '')+f'{name}/{name}_{i}.png',
                      result_action_type=3 if i==0 else 10,result_action_text='TYPED_SECRET',
                      result_touch_yx=[-1,-1],result_lift_yx=[-1,-1],action_type='input_text')
                 for i in range(2 if mode=='aitz' else 1)]
        (episode/(name+'.json')).write_text(json.dumps(records))
    return episode


class NaturalAdapterTests(unittest.TestCase):
    def test_three_adapters_complete_cache_and_length_independent_identity(self):
        for mode in ('android_control','memgui3k','aitz'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);episode=fixture(root,mode)
                opts=dict(dataset_mode=mode,context_mode='action_delta_v2',context_tokenizer=Tokenizer())
                with patch.dict(os.environ,dict(EVIDENCE_WORKERS='1',EVIDENCE_CACHE='1')),contextlib.redirect_stdout(io.StringIO()):
                    first=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',context_token_budget=10,**opts)
                    second=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',context_token_budget=10000,**opts)
                    with patch.dict(os.environ,dict(ACTION_DELTA_V2_TARGET_K='1')):
                        changed=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',context_token_budget=10,**opts)
                self.assertEqual(first[0]['target_intent'],'GOLD_SECRET')
                self.assertEqual(first[0]['input_prompt'],second[0]['input_prompt'])
                self.assertEqual(second.evidence_preprocessing_stats['cache_hits'],1)
                self.assertEqual(changed.evidence_preprocessing_stats['built'],1)
                self.assertIsNone(first.context_token_budget)
                self.assertIsNone(first.evidence_preprocessing_stats['source_length_limit'])
                self.assertGreater(first[0]['context_compression']['stats']['input_tokens'],10)
                self.assertIsNone(second.evidence_preprocessing_stats['source_length_limit'])
                self.assertEqual(first[0]['context_compression']['stats']['truncation_policy'],'none')
                for private in ('GOLD_SECRET','TYPED_SECRET','STEP_SECRET','COT_SECRET'):
                    self.assertNotIn(private,first[0]['input_prompt'])
                self.assertIn('"VISIBLE Before"\n"second row"',first[0]['input_prompt'])
                self.assertTrue((root/'action_delta_v2_cache').is_dir())
                self.assertFalse((root/'action_delta_cache').exists())
                if mode=='memgui3k':
                    label=json.loads((episode/'label.json').read_text());label['goal']='UPDATED_GOLD'
                    (episode/'label.json').write_text(json.dumps(label))
                    with patch.dict(os.environ,dict(EVIDENCE_WORKERS='1')),contextlib.redirect_stdout(io.StringIO()):
                        fresh=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',context_token_budget=10000,**opts)
                    self.assertEqual(fresh.evidence_preprocessing_stats['cache_hits'],1)
                    self.assertEqual(fresh[0]['target_intent'],'UPDATED_GOLD')
                    self.assertEqual(fresh[0]['input_prompt'],first[0]['input_prompt'])

    def test_process_workers_preserve_input_order(self):
        from action_delta_v2_cache import build_evidence_records
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            episodes=[fixture(root,'android_control',name) for name in ('b','a')]
            with patch.dict(os.environ,dict(EVIDENCE_WORKERS='2',EVIDENCE_CACHE='0')),contextlib.redirect_stdout(io.StringIO()):
                rows,stats=build_evidence_records(episodes,root/'ocr',Tokenizer(),10000,.8,True,'train','android_control')
            self.assertEqual([Path(row['traj_path']).name for row in rows],['b','a'])
            self.assertEqual(stats['workers'],2)
            self.assertEqual(stats['built'],2)


if __name__=='__main__':
    unittest.main()
