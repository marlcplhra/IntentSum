"""Geometry fidelity, unchanged evidence, literal payloads and cache/encoding."""
import contextlib
from dataclasses import replace
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
sys.path.insert(0,str(HERE/'runtime'))
import action_delta_v3_xy_type_context as xy
import action_delta_v3_grid2_type_context as final
import action_delta_v3_context as v3
from action_delta_v3_font import FontSettings
from action_delta_v4_data import ActionEventV4
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from source_tokenization import configure_tokenizer,tokenize_sources,decode_source
from test_action_delta import cell,obs,action,count
from test_action_delta_v2 import fixture
from transformers import T5Tokenizer
import train_text_t5_only_ocr as trainer


def assert_same_evidence(test,original,actual):
    for key in ('selected_events','selected_pages','initial_regions','font_filter','native_type_additions'):
        test.assertEqual(actual[key],original[key])
    old=original['input_prompt'][len(final.PREFIX)+2:].split('\n\n')
    new=actual['input_prompt'][len(xy.PREFIX)+2:].split('\n\n')
    test.assertEqual(len(old),len(new))
    for first,second in zip(old,new):
        first_body=[line for line in first.split('\n')[1:] if not line.endswith(':')]
        second_body=[line.split(': ',1)[1] for line in second.split('\n')[1:]]
        test.assertEqual(second_body,first_body)


class CoordinateTests(unittest.TestCase):
    def render(self,screens,actions,**kwargs):
        original=final.compress_trajectory(screens,actions,count,**kwargs)
        actual=xy.compress_trajectory(screens,actions,count,**kwargs)
        assert_same_evidence(self,original,actual)
        return actual

    def test_line_union_center_and_native_action_point_are_distinct(self):
        screens=[obs('o0',0,[cell(0,'One',x=.1,y=.4,w=.1,h=.04),
                              cell(1,'Two',x=.3,y=.4,w=.1,h=.04)])]
        a=ActionEventV4('a0','click',0,xy=(.31,.41),before_obs_id='o0')
        result=self.render(screens,[a])
        self.assertIn('(x=0.250, y=0.420): "One Two"',result['input_prompt'])
        self.assertIn('TAP on "Two" at (x=0.310, y=0.410)',result['input_prompt'])
        line=next(p for p in result['coordinate_annotations']['ocr'] if p['kind']=='text')
        self.assertEqual(line['cell_ids'],[0,1])

    def test_six_region_traversal_and_line_merging_are_preserved(self):
        screens=[obs('o0',0,[cell(0,'LeftLater',x=.1,y=.6),cell(1,'RightEarlier',x=.7,y=.4),
                              cell(2,'LeftTop',x=.1,y=.1),cell(3,'RightTop',x=.7,y=.1)])]
        result=self.render(screens,[])
        texts=[p['text'] for p in result['coordinate_annotations']['ocr'] if p['kind']=='text']
        self.assertEqual(texts,['LeftTop','RightTop','LeftLater','RightEarlier'])

    def test_literal_region_words_and_type_payload_are_untouched(self):
        payload='00123 "TOP LEFT"\n on MIDDLE RIGHT (x=0.250, y=0.500)'
        screens=[obs('o0',0,[cell(0,'MIDDLE RIGHT',x=.7,y=.5)])]
        a=ActionEventV4('a0','input_text',0,xy=(.71,.51),before_obs_id='o0',typed_text=payload)
        result=self.render(screens,[a])
        self.assertIn('TYPE '+json.dumps(payload),result['input_prompt'])
        self.assertIn('on "MIDDLE RIGHT" at (x=0.710, y=0.510)',result['input_prompt'])
        self.assertNotIn('\nMIDDLE RIGHT:',result['input_prompt'])
        self.assertNotIn('refer to the',result['input_prompt'])

    def test_region_fallback_missing_and_invalid_action_coordinates(self):
        screens=[obs('o0',0,[])]
        a=ActionEventV4('a0','click',0,xy=(.73,.49),before_obs_id='o0')
        result=self.render(screens,[a])
        self.assertIn('TAP on (x=0.730, y=0.490),',result['input_prompt'])
        for value in (None,(-1,-1),(math.nan,.5)):
            with self.subTest(value=value):
                result=self.render(screens,[replace(a,xy=value)])
                self.assertIn('After TAP,',result['input_prompt'])
                self.assertEqual(result['coordinate_annotations']['actions'],[])

    def test_empty_block_centers_are_explicitly_marker_positions(self):
        result=self.render([obs('o0',0,[])],[])
        rows=result['coordinate_annotations']['ocr']
        self.assertEqual(len(rows),6)
        self.assertEqual(rows[0]['position'],'(x=0.250, y=0.167)')
        self.assertEqual(rows[-1]['position'],'(x=0.750, y=0.833)')
        self.assertTrue(all(p['kind']=='empty_block' and not p['cell_ids'] for p in rows))

    def test_format_bounds_rounding_and_nonfinite_rejection(self):
        self.assertEqual(xy.coordinate((0,1)),'(x=0.000, y=1.000)')
        self.assertEqual(xy.coordinate((.123456,.987654)),'(x=0.123, y=0.988)')
        self.assertEqual(xy.coordinate((-.1,1.1)),'(x=0.000, y=1.000)')
        with self.assertRaises(ValueError):xy.coordinate((math.inf,.5))

    def test_font_decisions_and_filtered_markers_remain_reference(self):
        screens=[obs('o0',0,[cell(0,'Heading'),cell(1,'Normal',y=.3),cell(2,'Body',y=.4),
                              cell(3,'small text '*30,y=.8,h=.002)])]
        result=self.render(screens,[],font_settings=FontSettings(mode='all'),token_budget=1)
        self.assertGreater(result['stats']['font_filtered_lines'],0)
        marks=[p for p in result['coordinate_annotations']['ocr'] if p['kind']=='filtered_block']
        self.assertTrue(marks)
        self.assertIn('(x=0.250, y=0.833): SMALL_TEXT_OMITTED',result['input_prompt'])

    def test_coordinate_overhead_does_not_trigger_extra_font_filtering(self):
        screens=[obs('o0',0,[cell(0,'Heading'),cell(1,'Normal',y=.3),cell(2,'Body',y=.4),
                              cell(3,'small text '*20,y=.8,h=.002)])]
        budget=count(v3.compress_trajectory(screens,[],count)['input_prompt'])+1
        result=self.render(screens,[],font_settings=FontSettings(mode='over_budget'),token_budget=budget)
        self.assertEqual(result['stats']['font_filtered_lines'],0)
        self.assertGreater(result['stats']['input_tokens'],budget)

    def test_unknown_transition_and_empty_native_type(self):
        screens=[obs('o0',0,[]),obs('o3',3,[])]
        actions=[action('wait',0,'o0','o3'),ActionEventV4('a3','input_text',3,before_obs_id='o3',typed_text='')]
        result=self.render(screens,actions)
        self.assertIn('2. After UNKNOWN_TRANSITION',result['input_prompt'])
        self.assertIn('3. After TYPE "",',result['input_prompt'])


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=configure_tokenizer(T5Tokenizer.from_pretrained(
            str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True),xy.VERSION)

    def test_prefix_and_tail_survive_truncation_and_config_records_coordinates(self):
        prompt=xy.PREFIX+'\n\n0. Initial screen:\n'+('(x=0.100, y=0.200): "history"\n'*1000)+'1. After TYPE "00123", no new text.'
        ids=tokenize_sources(self.tokenizer,[prompt],256)['input_ids'][0]
        prefix=self.tokenizer.protected_prefix_ids
        self.assertEqual(len(ids),256)
        self.assertEqual(ids[:len(prefix)],prefix)
        self.assertIn('TYPE "00123"',decode_source(self.tokenizer,ids))
        cfg=trainer.context_options(xy.VERSION,256)
        self.assertEqual(cfg['coordinate_decimals'],3)
        self.assertEqual(cfg['layout_variant'],'xy')
        self.assertFalse(cfg['explicit_region_labels'])

    def test_three_adapters_cache_reuse_and_native_payload_invalidation(self):
        for mode in ('android_control','aitz','memgui3k'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);episode=fixture(root,mode)
                file=episode/('input.json' if mode=='memgui3k' else 'ep.json')
                data=json.loads(file.read_text())
                kwargs=dict(dataset_mode=mode,context_mode=xy.VERSION,context_token_budget=4096,context_tokenizer=self.tokenizer)
                with patch.dict(os.environ,EVIDENCE_WORKERS='1'),contextlib.redirect_stdout(io.StringIO()):
                    first=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    cached=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    self.assertEqual(cached.evidence_preprocessing_stats['cache_hits'],1)
                    if mode=='memgui3k':data['trajectory'][0]['action']['text']='changed'
                    elif mode=='aitz':data[0]['result_action_text']='changed'
                    else:data[0]['action_text']='changed'
                    file.write_text(json.dumps(data))
                    second=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                self.assertEqual(second.evidence_preprocessing_stats['built'],1)
                self.assertIn('TYPE "changed"',second[0]['input_prompt'])
                self.assertIn(xy.VERSION+'_cache',first.evidence_preprocessing_stats['cache_root'])
                self.assertNotIn('GOLD_SECRET',first[0]['input_prompt'])


if __name__=='__main__':unittest.main()
