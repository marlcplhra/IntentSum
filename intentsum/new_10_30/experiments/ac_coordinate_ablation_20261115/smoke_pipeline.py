"""CPU-only synthetic train -> best model -> inference -> local mock BiFact."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
sys.path.insert(0,str(HERE/'runtime'))
import prepare_ac_data_scale as scale
from test_action_delta_v2 import fixture
from smoke_action_delta_pipeline import MockBiFact
from transformers import T5Tokenizer,T5Config,T5ForConditionalGeneration


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,default=PROJECT/'output/ac_coordinate_ablation_20261115/pipeline_smoke')
    args=parser.parse_args();root=args.output_root.resolve()
    root.mkdir(parents=True,exist_ok=False)
    data,ocr=root/'source',root/'ocr';packages=[]
    for split,names in [('train',['train_a','train_b','train_c','train_d']),('validation',['valid']),('test',['test'])]:
        for name in names:
            staging=root/'staging'/name
            episode=fixture(staging,'android_control',name)
            source_json=next(episode.glob('*.json'))
            raw=json.loads(source_json.read_text());raw[0]['action_text']='00123'
            source_json.write_text(json.dumps(raw))
            dest=data/split/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(episode),dest)
            target=ocr/split/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(staging/'ocr'/name),target)
            if split=='train':packages.append(dict(episode=name,dominant_package='app',steps=1))
    package_path=root/'packages.json';package_path.write_text(json.dumps(packages))
    inv=scale.inventory(data,package_path);order,config=scale.build_order(inv['splits']['train'])
    scale.materialize(root/'subsets',inv,order,config,[50])
    tok=T5Tokenizer.from_pretrained(str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True)
    model=root/'tiny_model';tok.save_pretrained(model)
    T5ForConditionalGeneration(T5Config(vocab_size=len(tok),d_model=16,d_ff=32,num_layers=1,num_decoder_layers=1,
        num_heads=2,d_kv=8,dropout_rate=0.,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1)).save_pretrained(model)
    server=ThreadingHTTPServer(('127.0.0.1',0),MockBiFact)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    env=dict(os.environ,CPU_TRAIN='1',PYTHON=sys.executable,MODEL=str(model),AC_SCALE_ROOT=str(root/'subsets'),
        TRAIN_PERCENT='50',OCR_ROOT=str(ocr),AC_COORD_RUNS_BASE=str(root/'runs'),AC_COORD_CKPT_BASE=str(root/'checkpoints'),
        PRECISION='fp32',EPOCHS='1',BATCH_SIZE='1',GRADIENT_ACCUMULATION_STEPS='1',MAX_SOURCE_LENGTH='256',
        MAX_TARGET_LENGTH='8',EVAL_STEPS='0',EVIDENCE_WORKERS='2',GRADIENT_CHECKPOINTING='0',
        BIFACT_CONFIG=str(root/'no_external_config.sh'),BIFACT_API_KEY='local-mock',BIFACT_MODEL='mock-bifact',
        BIFACT_BASE_URL=f'http://127.0.0.1:{server.server_port}/v1',BIFACT_MAX_WORKERS='1',
        NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost',SKIP_INFERENCE='0',SKIP_BIFACT='0',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    command=['bash',str(PROJECT/'intentsum/new_10_30/run_ac_coordinate_ablation.sh')]
    try:subprocess.run(command+['train'],env=env,check=True)
    finally:server.shutdown()
    trained=next((root/'checkpoints').rglob('training_config.json'))
    cfg=json.loads(trained.read_text())
    assert cfg['train_episodes']==2 and cfg['val_episodes']==1
    assert cfg['context_mode']=='action_delta_v3_xy_type'
    assert cfg['context_options']['coordinate_decimals']==3
    result_path=next((root/'runs').rglob('result.json'))
    result=json.loads(result_path.read_text())
    inference=json.loads((result_path.parent/'inference_config.json').read_text())
    assert result['complete'] and result['valid_samples']==1
    assert cfg['context_options']==inference['context_options']
    # Ensure an incompatible representation is rejected on checkpoint reload.
    incompatible=root/'incompatible_checkpoint';incompatible.mkdir()
    for p in trained.parent.iterdir():
        if p.is_file() and p.name!='training_config.json':(incompatible/p.name).symlink_to(p)
    wrong_cfg=json.loads(trained.read_text());wrong_cfg['context_options']['position_representation']='coarse_regions'
    (incompatible/'training_config.json').write_text(json.dumps(wrong_cfg))
    wrong_env=dict(env,CHECKPOINT_PATH=str(incompatible),OUTPUT_DIR=str(root/'wrong_representation'),SKIP_BIFACT='1')
    wrong=subprocess.run(command+['inference'],env=wrong_env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (root/'wrong_representation.log').write_text(wrong.stdout)
    assert wrong.returncode!=0 and 'position_representation' in wrong.stdout
    verification=dict(passed=True,synthetic=True,benchmark_scores=False,train_episodes=2,val_episodes=1,
        test_predictions=1,mock_bifact_calls=MockBiFact.calls,training_config=str(trained),result=str(result_path),
        incompatible_checkpoint_rejected=True)
    (root/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification,indent=2))


if __name__=='__main__':main()
