"""Check frozen sampling identities, split integrity and existing loader compatibility."""
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import prepare_ac_data_scale as scale


class FrozenSamplingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root/'source'
        self.out = self.root/'subsets'
        packages = []
        for split, n in [('train',80),('validation',2),('test',3)]:
            for i in range(n):
                ep = self.source/split/f'{split}_{i:03d}'
                ep.mkdir(parents=True)
                steps = [dict(action_type='input_text' if i%3 == 0 else 'click')] * (i%12+1)
                (ep/'steps.json').write_text(json.dumps(steps))
                if split == 'train':
                    packages.append(dict(episode=ep.name,dominant_package='major' if i<60 else 'minor',
                                         package_source_missing=False,steps=len(steps)))
        empty = self.source/'train'/'empty';empty.mkdir();(empty/'steps.json').write_text('[]')
        self.packages = self.root/'packages.json';self.packages.write_text(json.dumps(packages))
        self.inv = scale.inventory(self.source,self.packages)
        self.order,self.config = scale.build_order(self.inv['splits']['train'])

    def prepare(self, percentages=(10,25,50,100)):
        scale.materialize(self.out,self.inv,self.order,self.config,percentages)

    def test_repeatable_nested_and_extension_preserves_existing_files(self):
        self.prepare()
        frozen={str(p):p.read_bytes() for p in self.out.rglob('*.json')}
        self.prepare((5,10,25,50,75,100))
        for p,raw in frozen.items():self.assertEqual(Path(p).read_bytes(),raw)
        previous=set()
        for percent in (5,10,25,50,75,100):
            ids=set(scale.read_json(self.out/f'p{percent:03d}/manifest.json')['train_episodes'])
            self.assertTrue(previous<=ids);previous=ids
            self.assertEqual(len(ids),scale.subset_size(80,percent))
        self.assertEqual(len(scale.verify(self.out)),6)
        self.assertEqual(len(previous),80)
        self.assertNotIn('empty',previous)

    def test_order_independent_of_input_enumeration_and_seed_changes_membership(self):
        rows=self.inv['splits']['train']
        other,_=scale.build_order(list(reversed(rows)))
        self.assertEqual(other,self.order)
        other,_=scale.build_order(rows,43)
        self.assertNotEqual(set(other[:20]),set(self.order[:20]))
        self.assertEqual(Counter(self.order),Counter(r['episode'] for r in rows))

    def test_app_quota_and_type_length_balance(self):
        rows=[dict(episode=f'e{i:04d}',app='A' if i<800 else 'B' if i<960 else 'C',
                   steps=i%12+1,has_type=i%3==0) for i in range(1000)]
        order,_=scale.build_order(rows)
        lookup={r['episode']:r for r in rows}
        for n in (100,250,500):
            chosen=[lookup[e] for e in order[:n]]
            count=Counter(r['app'] for r in chosen)
            for app,p in [('A',.8),('B',.16),('C',.04)]:self.assertLessEqual(abs(count[app]-n*p),1)
            self.assertLess(abs(sum(r['has_type'] for r in chosen)/n-1/3),.03)

    def test_existing_collection_cannot_be_silently_resampled(self):
        self.prepare()
        order,config=scale.build_order(self.inv['splits']['train'],43)
        with self.assertRaisesRegex(ValueError,'Frozen file differs'):
            scale.materialize(self.out,self.inv,order,config,[25])
        scale.verify(self.out)

    def test_extra_training_episode_is_rejected(self):
        self.prepare([10])
        (self.out/'p010/train/extra').symlink_to(self.source/'train/train_000',target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'Extra/missing'):scale.verify(self.out)

    def test_redirected_link_is_rejected(self):
        self.prepare([10])
        path=next((self.out/'p010/train').iterdir());path.unlink()
        path.symlink_to(self.source/'validation/validation_000',target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'Incorrect training link'):scale.verify(self.out)

    def test_mutated_training_source_is_rejected(self):
        self.prepare([10])
        p=next((self.out/'p010/train').glob('*/steps.json'))
        p.write_text('[{"action_type":"wait"}]')
        with self.assertRaisesRegex(ValueError,'Source trajectory changed'):scale.verify(self.out)

    def test_changed_validation_membership_is_rejected(self):
        self.prepare([10])
        p=self.source/'validation/new';p.mkdir();(p/'steps.json').write_text('[{}]')
        with self.assertRaisesRegex(ValueError,'membership changed'):scale.verify(self.out)

    def test_bad_package_inventory_is_rejected(self):
        items=scale.read_json(self.packages);items.pop();self.packages.write_text(json.dumps(items))
        with self.assertRaisesRegex(ValueError,'exactly'):scale.inventory(self.source,self.packages)


class ExistingLoaderTests(unittest.TestCase):
    def test_symlink_view_uses_identical_images_prompts_and_cache_keys(self):
        from test_action_delta_v2 import fixture
        from action_delta_v4_data import episode_identity,load_action_delta
        from action_delta_v3_grid2_type_context import compress_trajectory
        from action_delta_v3_font import FontSettings
        from training_data import build_training_datasets
        from transformers import T5Tokenizer
        from source_tokenization import configure_tokenizer
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'data';ocr=root/'ocr';packages=[]
            for split,names in [('train',['train_a','train_b','train_c','train_d']),('validation',['valid']),('test',['test'])]:
                for name in names:
                    staging=root/'staging'/name
                    ep=fixture(staging,'android_control',name)
                    target=source/split/name;target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.move(str(ep),target)
                    ocr_target=ocr/split/name;ocr_target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.move(str(staging/'ocr'/name),ocr_target)
                    if split=='train':
                        packages.append(dict(episode=name,dominant_package='app',package_source_missing=False,
                                             steps=len(json.loads(next(target.glob('*.json')).read_text()))))
            package_path=root/'packages.json';package_path.write_text(json.dumps(packages))
            inv=scale.inventory(source,package_path);order,config=scale.build_order(inv['splits']['train'])
            out=root/'subsets';scale.materialize(out,inv,order,config,[50])
            scale.verify(out)
            for split in ('train','validation','test'):
                linked=next((out/'p050'/split).iterdir());original=source/split/linked.name
                self.assertEqual(episode_identity(linked,ocr/split,'android_control'),episode_identity(original,ocr/split,'android_control'))
                first=load_action_delta(original,ocr/split,'android_control')
                second=load_action_delta(linked,ocr/split,'android_control')
                render=lambda data:compress_trajectory(data[0],data[1],lambda s:len(s.split()),font_settings=FontSettings(mode='off'))
                self.assertEqual(render(first),render(second))
            model=scale.PROJECT.parent/'LLM/flan-t5-base'
            tok=configure_tokenizer(T5Tokenizer.from_pretrained(str(model),local_files_only=True),'action_delta_v3_grid2_type')
            with patch.dict(os.environ,dict(EVIDENCE_WORKERS='1')),contextlib.redirect_stdout(io.StringIO()):
                train,val=build_training_datasets(ocr_root=str(ocr/'train'),dataset_mode='android_control',seed=42,
                    train_original_data_path=str(out/'p050/train'),val_original_data_path=str(out/'p050/validation'),
                    val_ocr_data_path=str(ocr/'validation'),context_mode='action_delta_v3_grid2_type',
                    context_tokenizer=tok,context_token_budget=4096)
            self.assertEqual(len(train),2);self.assertEqual(len(val),1)


if __name__=='__main__':unittest.main()
