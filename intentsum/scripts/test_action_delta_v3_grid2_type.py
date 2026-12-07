"""TYPE-only change, historical v3 invariants, cache isolation and model entry."""
import contextlib
from dataclasses import replace
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer
import action_delta_v3_grid2_type_context as final
import action_delta_v3_context as v3
from action_delta_v3_font import FontSettings
from action_delta_v4_data import ActionEventV4
from action_delta_v3_grid2_type_cache import build_evidence_records
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from source_tokenization import configure_tokenizer, tokenize_sources, decode_source
from test_action_delta import cell, obs, action, count
from test_action_delta_v2 import fixture
import train_text_t5_only_ocr as trainer

ROOT = Path(__file__).resolve().parents[2]
MODEL = Path(os.environ.get('INTENTSUM_TEST_MODEL', ROOT/'models/flan-t5-base'))
spec = importlib.util.spec_from_file_location('original_grid_layout',
    ROOT/'intentsum/new_10_30/layout_grid_fulltrain_20261110/layout.py')
historical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)


class TypeOnlyTests(unittest.TestCase):
    def render(self, screens, actions, **kwargs):
        before = v3.compress_trajectory(screens, actions, count, **kwargs)
        baseline = historical.render(before, screens, 'grid2')
        after = final.compress_trajectory(screens, actions, count, **kwargs)
        for key in ('selected_events','selected_pages','font_filter','initial_regions'):
            self.assertEqual(after[key], before[key])
        return baseline, after

    def test_literal_insert_is_only_change_and_position_wording_stays(self):
        payload = '00123 "quoted"\nnext\tline \\ TOP LEFT'
        screens = [obs('o0',0,[cell(0,'Search',x=.7,y=.5)])]
        actions = [ActionEventV4('a0','input_text',0,xy=(.75,.51),before_obs_id='o0',typed_text=payload)]
        before, result = self.render(screens, actions)
        self.assertIn('TYPE on "Search" at MIDDLE RIGHT', before)
        self.assertEqual(result['input_prompt'], before.replace('1. After TYPE',
            '1. After TYPE '+json.dumps(payload),1))
        self.assertNotIn('in the',result['input_prompt'])

    def test_missing_payload_and_non_type_actions_are_exact_baseline(self):
        for kind,payload in [('input_text',None),('click','not a TYPE'),('wait','not a TYPE')]:
            actions=[ActionEventV4('a0',kind,0,xy=(.75,.5),before_obs_id='o0',typed_text=payload)]
            before,result=self.render([obs('o0',0,[])],actions)
            self.assertEqual(before,result['input_prompt'])
            self.assertEqual(result['native_type_additions'],[])

    def test_empty_string_is_preserved_without_fabricating_coordinates(self):
        actions=[ActionEventV4('a0','input_text',0,before_obs_id='o0',typed_text='')]
        _,result=self.render([obs('o0',0,[])],actions)
        self.assertIn('After TYPE "", the result is not observed.',result['input_prompt'])

    def test_payload_length_does_not_trigger_font_filter(self):
        screens=[obs('o0',0,[cell(0,'Heading'),cell(1,'Normal',y=.3),cell(2,'Body',y=.4),
                              cell(3,'small text '*30,y=.8,h=.002)])]
        plain=ActionEventV4('a0','input_text',0,before_obs_id='o0')
        budget=count(v3.compress_trajectory(screens,[plain],count)['input_prompt'])+1
        before,result=self.render(screens,[replace(plain,typed_text='long input '*500)],
            font_settings=FontSettings(mode='over_budget'),token_budget=budget)
        self.assertEqual(result['stats']['font_filtered_lines'],0)
        self.assertIn('small text',result['input_prompt'])
        self.assertGreater(result['stats']['input_tokens'],budget)

    def test_font_filter_omission_markers_and_target_top2_remain_v3(self):
        screens=[obs('o0',0,[cell(0,'Heading'),cell(1,'Normal',y=.3),cell(2,'Body',y=.4),
                              cell(3,'small text '*30,y=.8,h=.002)])]
        before,result=self.render(screens,[],font_settings=FontSettings(mode='all'),token_budget=1)
        self.assertEqual(before,result['input_prompt'])
        self.assertIn('SMALL_TEXT_OMITTED',before)
        self.assertEqual(final.configuration()['target_k'],2)

    def test_missing_transition_does_not_shift_type_alignment(self):
        screens=[obs('o0',0,[]),obs('o3',3,[])]
        actions=[action('wait',0,'o0','o3'),ActionEventV4('a3','input_text',3,before_obs_id='o3',typed_text='native')]
        before,result=self.render(screens,actions)
        self.assertIn('2. After UNKNOWN_TRANSITION',before)
        self.assertEqual(result['input_prompt'],before.replace('3. After TYPE','3. After TYPE "native"',1))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL.is_dir():
            raise unittest.SkipTest('Set INTENTSUM_TEST_MODEL to a local FLAN-T5 tokenizer directory')
        torch.set_num_threads(1)
        cls.tokenizer=configure_tokenizer(T5Tokenizer.from_pretrained(str(MODEL),local_files_only=True),final.VERSION)

    def test_historical_prefix_and_tail_tokenization(self):
        self.assertEqual(final.PREFIX,historical.prefix('grid2'))
        text=final.PREFIX+'\n\n0. Initial screen:\n'+('"history"\n'*1000)+'1. After TYPE "00123", no new text.'
        ids=tokenize_sources(self.tokenizer,[text],192)['input_ids'][0]
        self.assertEqual(len(ids),192)
        self.assertEqual(ids[:len(self.tokenizer.protected_prefix_ids)],self.tokenizer.protected_prefix_ids)
        self.assertIn('TYPE "00123"',decode_source(self.tokenizer,ids))

    def test_three_dataset_adapters_cache_payload_and_label_independence(self):
        for mode in ('android_control','aitz','memgui3k'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);episode=fixture(root,mode)
                file=episode/('input.json' if mode=='memgui3k' else 'ep.json')
                data=json.loads(file.read_text())
                if mode=='android_control':
                    data[0]['action_text']='00123'
                    file.write_text(json.dumps(data))
                kwargs=dict(dataset_mode=mode,context_mode=final.VERSION,context_token_budget=4096,context_tokenizer=self.tokenizer)
                with patch.dict(os.environ,dict(EVIDENCE_WORKERS='1')),contextlib.redirect_stdout(io.StringIO()):
                    first=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    cached=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                    self.assertEqual(cached.evidence_preprocessing_stats['cache_hits'],1)
                    new='changed native text'
                    if mode=='memgui3k':data['trajectory'][0]['action']['text']=new
                    elif mode=='aitz':data[0]['result_action_text']=new
                    else:data[0]['action_text']=new
                    file.write_text(json.dumps(data))
                    second=OCRTextGUITrajectoryDataset(root/'data/train',root/'ocr',**kwargs)
                self.assertEqual(second.evidence_preprocessing_stats['built'],1)
                self.assertIn('TYPE '+json.dumps(new),second[0]['input_prompt'])
                self.assertNotIn('GOLD_SECRET',first[0]['input_prompt'])
                self.assertNotIn('COT_SECRET',first[0]['input_prompt'])
                self.assertIn(final.VERSION+'_cache',second.evidence_preprocessing_stats['cache_root'])

    def test_tiny_train_checkpoint_reload_and_inference(self):
        def tiny(*args,**kwargs):
            return T5ForConditionalGeneration(T5Config(vocab_size=len(self.tokenizer),d_model=16,d_ff=32,
                num_layers=1,num_decoder_layers=1,num_heads=2,d_kv=8,dropout_rate=0.,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1))
        prompt=final.compress_trajectory([obs('o0',0,[])],
            [ActionEventV4('a0','input_text',0,before_obs_id='o0',typed_text='shoe')],count)['input_prompt']
        rows=[dict(input_prompt=prompt,target_intent='Find shoes',traj_path='fixture')]
        with tempfile.TemporaryDirectory() as directory,patch.object(trainer,'build_training_datasets',return_value=(rows,rows)), \
                patch.object(trainer.T5ForConditionalGeneration,'from_pretrained',side_effect=tiny), \
                patch('torch.cuda.is_available',return_value=False),patch.object(trainer.plt,'savefig'),contextlib.redirect_stdout(io.StringIO()):
            checkpoint=Path(trainer.train(ocr_root='fixture',epochs=1,note='type-only-test',subset_size=-1,
                patience=1,batch_size=1,model_name=str(MODEL),ocr_thresh=.8,max_history_steps=3,top_k=15,
                compress_history=False,seed=42,dataset_mode='android_control',context_mode=final.VERSION,
                max_source_length=192,max_target_length=8,eval_steps=0,ckpt_base=directory))
            config=json.loads((checkpoint/'training_config.json').read_text())
            self.assertEqual(config['context_options']['base_experiment'],final.BASE_EXPERIMENT)
            self.assertEqual(config['context_options']['font_filter']['mode'],'over_budget')
            self.assertEqual(config['context_options']['target_k'],2)
            with patch.object(trainer,'OCRTextGUITrajectoryDataset',return_value=rows):
                trainer.inference(str(checkpoint),str(MODEL),'fixture','fixture',.8,3,15,False,1,'beam',2,.7,.9,
                    False,dataset_mode='android_control',output_dir=str(Path(directory)/'inference'),
                    context_mode=final.VERSION,max_source_length=192,max_target_length=8)
            infer=json.loads((Path(directory)/'inference/inference_config.json').read_text())
            self.assertEqual(infer['context_options'],config['context_options'])
            self.assertEqual(infer['no_repeat_ngram_size'],0)


if __name__=='__main__':
    unittest.main()
