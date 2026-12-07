"""Single-module semantics, fixed evidence, no action-text leakage and tail encoding."""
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

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
sys.path.insert(0,str(HERE/'runtime'))
import action_delta_v3_modules_context as modules
import action_delta_v3_grid2_type_context as final
import action_delta_v3_context as base
from action_delta_v3_font import FontSettings
from action_delta_v4_data import ActionEventV4
from action_delta_v2_context import group_lines,REGIONS
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from source_tokenization import configure_tokenizer,tokenize_sources,decode_source
from test_action_delta import cell,obs,action,count
from test_action_delta_v2 import fixture
from transformers import T5Tokenizer
import train_text_t5_only_ocr as trainer


@contextlib.contextmanager
def select(variant):
    with patch.dict(os.environ,AC_MODULE_VARIANT=variant):
        importlib.reload(modules)
        yield
    importlib.reload(modules)


class ModuleTests(unittest.TestCase):
    def setUp(self):
        self.screens=[obs('o0',0,[cell(0,'Anchor',y=.2),cell(1,'Old',x=.7,y=.5)]),
                      obs('o1',1,[cell(0,'Anchor',y=.2),cell(1,'New',x=.7,y=.5)]),
                      obs('o2',2,[cell(0,'Anchor',y=.2),cell(1,'New',x=.7,y=.5)])]
        self.actions=[ActionEventV4('a0','input_text',0,xy=(.75,.51),before_obs_id='o0',after_obs_id='o1',typed_text='NATIVE_SECRET'),
                      action('click',1,'o1','o2',(.75,.51)),action('navigate_back',2,'o2',None)]

    def test_full_is_exact_final_prompt_and_metadata(self):
        old=final.compress_trajectory(self.screens,self.actions,count)
        with select('full'):new=modules.compress_trajectory(self.screens,self.actions,count)
        for key in ('input_prompt','selected_events','selected_pages','font_filter','initial_regions','native_type_additions'):
            self.assertEqual(new[key],old[key])

    def test_no_font_retains_small_rows_and_removes_filter_markers(self):
        screens=[obs('o0',0,[cell(0,'Heading'),cell(1,'Normal',y=.3),cell(2,'Body',y=.4),
                            cell(3,'small text '*30,y=.8,h=.002)])]
        old=final.compress_trajectory(screens,[],count,font_settings=FontSettings(mode='all'),token_budget=1)
        self.assertGreater(old['stats']['font_filtered_lines'],0)
        with select('no_font'):
            result=modules.compress_trajectory(screens,[],count,font_settings=FontSettings(mode='all'),token_budget=1)
            self.assertEqual(modules.configuration()['font_filter']['mode'],'off')
        self.assertEqual(result['stats']['font_filtered_lines'],0)
        self.assertIn('small text small text',result['input_prompt'])
        self.assertNotIn('SMALL_TEXT_OMITTED',result['input_prompt'])

    def test_no_diff_repeats_unchanged_text_and_unchanged_frames(self):
        old=final.compress_trajectory(self.screens,self.actions,count)
        with select('no_diff'):
            result=modules.compress_trajectory(self.screens,self.actions,count)
        self.assertEqual(old['input_prompt'].count('"Anchor"'),1)
        self.assertEqual(result['input_prompt'].count('"Anchor"'),3)
        self.assertEqual(result['input_prompt'].count('"New"'),3) # two screens + click target
        self.assertNotIn('no new text',result['input_prompt'])
        self.assertIn('TYPE "NATIVE_SECRET"',result['input_prompt'])
        for a,b in zip(result['selected_events'],old['selected_events']):
            for key in ('before','after','matches','target','page_kind','action_type','source_step'):
                self.assertEqual(a[key],b[key])
        self.assertIn('3. After PRESS_BACK, the result is not observed.',result['input_prompt'])

    def test_no_diff_expands_frames_before_font_selection(self):
        with select('no_diff'):
            raw,_=modules.full_screen_candidates(self.screens,self.actions,count,modules.Settings())
            result=modules.compress_trajectory(self.screens,self.actions,count,font_settings=FontSettings(mode='off'))
        by_id={o.id:o for o in self.screens}
        for event in raw['selected_events']:
            if event['after'] is None:continue
            expected={c.id for c in by_id[event['after']].cells}
            actual={cid for lines in event['regions'].values() for line in lines for cid in line['cell_ids']}
            self.assertEqual(actual,expected)
        self.assertEqual(result['stats']['full_screen_blocks'],3)
        self.assertEqual([e['page_kind'] for e in result['selected_events']],['same','same','unobserved'])

    def test_no_action_preserves_ocr_diff_font_and_neutralizes_headers(self):
        old=final.compress_trajectory(self.screens,self.actions,count)
        with select('no_action'):result=modules.compress_trajectory(self.screens,self.actions,count)
        for key in ('selected_events','selected_pages','initial_regions','font_filter'):
            self.assertEqual(result[key],old[key])
        for fragment in ('After ','TYPE','TAP','PRESS_BACK','NATIVE_SECRET','at MIDDLE RIGHT','UNKNOWN_TRANSITION'):
            self.assertNotIn(fragment,result['input_prompt'])
        self.assertIn('1. Screen update, these are added:',result['input_prompt'])
        self.assertIn('2. Screen update, no new text.',result['input_prompt'])
        self.assertEqual(len(result['input_screen_sections']),3)
        self.assertEqual(result['native_type_additions'],[])

    def test_no_action_does_not_delete_literal_action_words_or_ocr(self):
        screens=[obs('o0',0,[cell(0,'TYPE TAP TOP LEFT')])]
        actions=[ActionEventV4('a0','input_text',0,before_obs_id='o0',typed_text='PRIVATE_INPUT')]
        with select('no_action'):result=modules.compress_trajectory(screens,actions,count)
        self.assertIn('"TYPE TAP TOP LEFT"',result['input_prompt'])
        self.assertNotIn('PRIVATE_INPUT',result['input_prompt'])
        self.assertEqual(len(result['input_prompt'].split('\n\n')),2)

    def test_no_action_native_payload_changes_do_not_change_prompt(self):
        with select('no_action'):
            a=modules.compress_trajectory(self.screens,self.actions,count)
            changed=[replace(self.actions[0],typed_text='Completely different'),*self.actions[1:]]
            b=modules.compress_trajectory(self.screens,changed,count)
        self.assertEqual(a['input_prompt'],b['input_prompt'])

    def test_gaps_and_type_alignment_without_added_terminal_screenshot(self):
        screens=[obs('o0',0,[]),obs('o3',3,[])]
        actions=[action('wait',0,'o0','o3'),ActionEventV4('a3','input_text',3,before_obs_id='o3',typed_text='native')]
        for variant in modules.VARIANTS:
            with select(variant):result=modules.compress_trajectory(screens,actions,count)
            if variant=='no_action':
                self.assertNotIn('UNKNOWN_TRANSITION',result['input_prompt'])
                self.assertNotIn('native',result['input_prompt'])
                self.assertEqual(len(result['input_screen_sections']),2)
            else:self.assertIn('3. After TYPE "native",',result['input_prompt'])

    def test_custom_font_filter_matches_shared_implementation(self):
        raw=base.render_v2(self.screens,self.actions,count,modules.Settings())
        expected=base.compress_trajectory(self.screens,self.actions,count,font_settings=FontSettings(mode='all'),token_budget=1)
        actual=modules.apply_reference_font(raw,self.screens,count,modules.Settings(),FontSettings(mode='all'),1)
        for key in ('input_prompt','selected_pages','font_filter','stats'):
            self.assertEqual(actual[key],expected[key])


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=T5Tokenizer.from_pretrained(str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True)

    def test_all_variants_keep_complete_prefix_and_final_tokens_within_4096(self):
        for variant in modules.VARIANTS:
            with self.subTest(variant=variant),select(variant):
                configure_tokenizer(self.tokenizer,modules.VERSION)
                prompt=modules.PREFIX+'\n\n0. Initial screen:\n"EARLIEST_MARKER"\n'+('"middle history"\n'*5000)+'9. Last screen:\n"LATEST_MARKER"'
                all_ids=self.tokenizer.encode(prompt,add_special_tokens=True,verbose=False)
                for limit in (256,4096):
                    ids=tokenize_sources(self.tokenizer,[prompt],limit)['input_ids'][0]
                    prefix=self.tokenizer.protected_prefix_ids
                    self.assertEqual(ids,prefix+all_ids[-(limit-len(prefix)):])
                    self.assertEqual(len(ids),limit)
                    self.assertEqual(ids[-1],self.tokenizer.eos_token_id)
                    self.assertNotIn('EARLIEST_MARKER',decode_source(self.tokenizer,ids))
                    self.assertIn('LATEST_MARKER',decode_source(self.tokenizer,ids))
                self.assertEqual(trainer.context_options(modules.VERSION,4096)['truncation_policy'],'preserve_prefix_keep_tail')

    def test_four_cache_identities_and_reuse_via_loader(self):
        roots=set()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);ep=fixture(root,'android_control')
            path=ep/'ep.json';data=json.loads(path.read_text());data[0]['action_text']='NATIVE_ONLY'
            path.write_text(json.dumps(data))
            for variant in modules.VARIANTS:
                with select(variant),patch.dict(os.environ,EVIDENCE_WORKERS='1'),contextlib.redirect_stdout(io.StringIO()):
                    configure_tokenizer(self.tokenizer,modules.VERSION)
                    kwargs=dict(dataset_mode='android_control',context_mode=modules.VERSION,
                                context_token_budget=4096,context_tokenizer=self.tokenizer)
                    first=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    second=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    roots.add(first.evidence_preprocessing_stats['cache_root'])
                    self.assertEqual(second.evidence_preprocessing_stats['cache_hits'],1)
                    if variant=='no_action':self.assertNotIn('NATIVE_ONLY',first[0]['input_prompt'])
                    else:self.assertIn('NATIVE_ONLY',first[0]['input_prompt'])
            self.assertEqual(len(roots),4)


if __name__=='__main__':unittest.main()
