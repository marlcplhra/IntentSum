"""Controlled layout rendering, native text, cache and source-token invariants."""
import contextlib
from dataclasses import replace
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0, str(HERE/'runtime'))
import action_delta_v3_context as v3
import action_delta_v3_grid2_type_context as final
import action_delta_v3_layout_type_context as layout
from action_delta_v3_font import FontSettings
from action_delta_v4_data import ActionEventV4
from evidence_cache import context_identity
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from source_tokenization import configure_tokenizer, tokenize_sources, decode_source
from test_action_delta import cell, obs, action, count
from test_action_delta_v2 import fixture
from transformers import T5Tokenizer
import train_text_t5_only_ocr as trainer


@contextlib.contextmanager
def select(variant):
    with patch.dict(os.environ, AC_LAYOUT=variant):
        importlib.reload(layout)
        yield
    importlib.reload(layout)


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.screens = [obs('o0',0,[cell(0,'Cancel',x=.1,y=.5),cell(1,'Save',x=.75,y=.5)]),
                        obs('o1',1,[cell(0,'Cancel',x=.1,y=.5),cell(1,'Saved',x=.75,y=.5)])]
        self.actions = [ActionEventV4('a0','input_text',0,xy=(.77,.51),before_obs_id='o0',
                                     after_obs_id='o1',typed_text='00123 "TOP LEFT"\nline')]

    def test_3x2_is_exact_selected_final_prompt(self):
        expected = final.compress_trajectory(self.screens,self.actions,count)
        with select('3x2'):
            actual = layout.compress_trajectory(self.screens,self.actions,count)
        self.assertEqual(actual['input_prompt'],expected['input_prompt'])
        self.assertEqual(actual['native_type_additions'],expected['native_type_additions'])

    def test_same_targets_pages_retained_ocr_and_type_across_variants(self):
        baseline = final.compress_trajectory(self.screens,self.actions,count)
        for variant in layout.VARIANTS:
            with self.subTest(variant=variant), select(variant):
                actual = layout.compress_trajectory(self.screens,self.actions,count)
                for key in ('selected_events','selected_pages','initial_regions','font_filter','native_type_additions'):
                    self.assertEqual(actual[key],baseline[key])
                self.assertIn(json.dumps(self.actions[0].typed_text),actual['input_prompt'])
                self.assertNotIn('goes to a new page',actual['input_prompt'])

    def test_none_removes_only_generated_locations_not_literal_text(self):
        screens = [obs('o0',0,[cell(0,'TOP LEFT',x=.75,y=.5)])]
        events = [replace(self.actions[0],after_obs_id=None)]
        with select('none'):
            text = layout.compress_trajectory(screens,events,count)['input_prompt']
        self.assertIn(' on "TOP LEFT"',text)
        self.assertIn(json.dumps(events[0].typed_text),text)
        self.assertNotIn('MIDDLE:',text)
        self.assertNotIn(' at MIDDLE',text)
        self.assertNotIn('refer to the',text)

    def test_action_fallback_and_no_coordinate_cases(self):
        for variant,expected in [('none','After TAP,'),('3x1','After TAP on MIDDLE,'),
                                 ('3x2','After TAP on MIDDLE RIGHT,'),('3x3','After TAP on MIDDLE RIGHT,')]:
            with self.subTest(variant=variant), select(variant):
                screens = [obs('o0',0,[])]
                a = ActionEventV4('a0','click',0,xy=(.8,.5),before_obs_id='o0')
                self.assertIn(expected,layout.compress_trajectory(screens,[a],count)['input_prompt'])
                noxy = replace(a,action_type='input_text',xy=None,typed_text='')
                self.assertIn('After TYPE "",',layout.compress_trajectory(screens,[noxy],count)['input_prompt'])

    def test_rows_columns_and_cross_column_line_merge(self):
        for variant in layout.VARIANTS:
            with self.subTest(variant=variant), select(variant):
                text = layout.compress_trajectory(self.screens[:1],self.actions[:0],count)['input_prompt']
                if variant in ('none','3x1'):
                    self.assertIn('"Cancel Save"',text)
                else:
                    self.assertIn('MIDDLE LEFT:\n"Cancel"',text)
                    self.assertIn('MIDDLE RIGHT:\n"Save"',text)
                if variant == '3x1':self.assertIn('MIDDLE:\n',text)
                if variant == '3x3':self.assertIn('MIDDLE CENTER:\nNONE',text)

    def test_3x1_explicit_location_on_ocr_target(self):
        with select('3x1'):
            text = layout.compress_trajectory(self.screens,self.actions,count)['input_prompt']
        self.assertIn('on "Save" at MIDDLE,',text)
        self.assertNotIn('RIGHT',text)

    def test_font_filter_identical_and_omissions_rendered(self):
        screens = [obs('o0',0,[cell(0,'Heading'),cell(1,'Normal',y=.3),cell(2,'Body',y=.4),
                               cell(3,'small text '*30,y=.8,h=.002)])]
        baseline = final.compress_trajectory(screens,[],count,font_settings=FontSettings(mode='all'),token_budget=1)
        self.assertGreater(baseline['stats']['font_filtered_lines'],0)
        for variant in layout.VARIANTS:
            with self.subTest(variant=variant), select(variant):
                actual = layout.compress_trajectory(screens,[],count,font_settings=FontSettings(mode='all'),token_budget=1)
                self.assertEqual(actual['font_filter'],baseline['font_filter'])
                self.assertNotIn('small text small text',actual['input_prompt'])
                if variant != 'none':self.assertIn('SMALL_TEXT_OMITTED',actual['input_prompt'])

    def test_unknown_transition_keeps_type_alignment(self):
        screens = [obs('o0',0,[]),obs('o3',3,[])]
        actions = [action('wait',0,'o0','o3'),ActionEventV4('a3','input_text',3,before_obs_id='o3',typed_text='native')]
        for variant in layout.VARIANTS:
            with self.subTest(variant=variant), select(variant):
                text = layout.compress_trajectory(screens,actions,count)['input_prompt']
                self.assertIn('2. After UNKNOWN_TRANSITION',text)
                self.assertIn('3. After TYPE "native"',text)

    def test_coordinate_boundaries(self):
        for variant,locations in [('3x1',['MIDDLE','BOTTOM']),('3x2',['MIDDLE RIGHT','BOTTOM RIGHT']),
                                  ('3x3',['MIDDLE CENTER','BOTTOM RIGHT'])]:
            with select(variant):
                for xy,location in zip([(.5,1/3),(1,1)],locations):
                    a = ActionEventV4('a0','click',0,xy=xy,before_obs_id='o0')
                    self.assertIn('on '+location+',',layout.compress_trajectory([obs('o0',0,[])],[a],count)['input_prompt'])


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = T5Tokenizer.from_pretrained(str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True)

    def test_instruction_prefix_and_tail_protected_in_every_variant(self):
        for variant in layout.VARIANTS:
            with self.subTest(variant=variant), select(variant):
                configure_tokenizer(self.tokenizer,layout.VERSION)
                text = layout.PREFIX+'\n\n0. Initial screen:\n'+('"history"\n'*1000)+'1. After TYPE "00123", no new text.'
                ids = tokenize_sources(self.tokenizer,[text],192)['input_ids'][0]
                prefix = self.tokenizer.protected_prefix_ids
                self.assertEqual(len(ids),192)
                self.assertEqual(ids[:len(prefix)],prefix)
                self.assertIn('TYPE "00123"',decode_source(self.tokenizer,ids))
                self.assertEqual(trainer.context_options(layout.VERSION,192)['layout_variant'],variant)

    def test_cache_separation_and_reuse_through_actual_loader(self):
        roots = set()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ep = fixture(root,'android_control')
            data = json.loads((ep/'ep.json').read_text());data[0]['action_text']='00123'
            (ep/'ep.json').write_text(json.dumps(data))
            for variant in layout.VARIANTS:
                with self.subTest(variant=variant), select(variant), patch.dict(os.environ,EVIDENCE_WORKERS='1'), contextlib.redirect_stdout(io.StringIO()):
                    configure_tokenizer(self.tokenizer,layout.VERSION)
                    kwargs = dict(dataset_mode='android_control',context_mode=layout.VERSION,
                                  context_token_budget=4096,context_tokenizer=self.tokenizer)
                    first = OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    again = OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    roots.add(first.evidence_preprocessing_stats['cache_root'])
                    self.assertEqual(first.evidence_preprocessing_stats['built'],1)
                    self.assertEqual(again.evidence_preprocessing_stats['cache_hits'],1)
                    self.assertIn('TYPE "00123"',first[0]['input_prompt'])
                    self.assertNotIn('GOLD_SECRET',first[0]['input_prompt'])
            self.assertEqual(len(roots),4)


if __name__ == '__main__':unittest.main()
