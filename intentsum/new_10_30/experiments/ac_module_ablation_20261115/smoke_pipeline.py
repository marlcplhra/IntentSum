"""All four CPU pipelines on synthetic data, with a local mock BiFact service."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
sys.path.insert(0,str(HERE/'runtime'))
import prepare_ac_data_scale as scale
from test_action_delta_v2 import fixture
from smoke_action_delta_pipeline import MockBiFact
from transformers import T5Tokenizer,T5Config,T5ForConditionalGeneration


def main():
    root = PROJECT/'output/ac_module_ablation_20261115/pipeline_smoke'
    root.mkdir(parents=True,exist_ok=False)
    data,ocr = root/'source',root/'ocr'
    packages = []
    for split,names in [('train',['train_a','train_b','train_c','train_d']),('validation',['valid']),('test',['test'])]:
        for name in names:
            staging = root/'staging'/name
            ep = fixture(staging,'android_control',name)
            episode_json = next(ep.glob('*.json'))
            raw = json.loads(episode_json.read_text());raw[0]['action_text']='00123'
            episode_json.write_text(json.dumps(raw))
            dest = data/split/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(ep),dest)
            dest_ocr = ocr/split/name;dest_ocr.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(staging/'ocr'/name),dest_ocr)
            if split == 'train':packages.append(dict(episode=name,dominant_package='app',steps=1))
    package_path = root/'packages.json';package_path.write_text(json.dumps(packages))
    inv = scale.inventory(data,package_path);order,config = scale.build_order(inv['splits']['train'])
    scale.materialize(root/'subsets',inv,order,config,[50])
    tok = T5Tokenizer.from_pretrained(str(PROJECT.parent/'LLM/flan-t5-base'),local_files_only=True)
    model = root/'tiny_model';tok.save_pretrained(model)
    T5ForConditionalGeneration(T5Config(vocab_size=len(tok),d_model=16,d_ff=32,num_layers=1,num_decoder_layers=1,
        num_heads=2,d_kv=8,dropout_rate=0.,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1)).save_pretrained(model)
    server = ThreadingHTTPServer(('127.0.0.1',0),MockBiFact)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    env = dict(os.environ,CPU_TRAIN='1',PYTHON=sys.executable,MODEL=str(model),AC_SCALE_ROOT=str(root/'subsets'),
        TRAIN_PERCENT='50',OCR_ROOT=str(ocr),AC_MODULE_RUNS_BASE=str(root/'runs'),AC_MODULE_CKPT_BASE=str(root/'checkpoints'),
        PRECISION='fp32',EPOCHS='1',BATCH_SIZE='1',GRADIENT_ACCUMULATION_STEPS='1',MAX_SOURCE_LENGTH='256',
        MAX_TARGET_LENGTH='8',EVAL_STEPS='0',EVIDENCE_WORKERS='2',GRADIENT_CHECKPOINTING='0',
        BIFACT_CONFIG=str(root/'no_external_config.sh'),BIFACT_API_KEY='local-mock',BIFACT_MODEL='mock-bifact',
        BIFACT_BASE_URL=f'http://127.0.0.1:{server.server_port}/v1',BIFACT_MAX_WORKERS='1',
        NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost',SKIP_INFERENCE='0',SKIP_BIFACT='0',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    command = ['bash',str(PROJECT/'intentsum/new_10_30/run_ac_module_ablation.sh')]
    try:
        subprocess.run(command+['all','train'],env=env,check=True)
    finally:
        server.shutdown()
    runs = {}
    for path in (root/'checkpoints').rglob('training_config.json'):
        cfg = json.loads(path.read_text())
        variant = cfg['context_options']['ablation_variant']
        assert cfg['train_episodes'] == 2 and cfg['val_episodes'] == 1
        assert cfg['context_mode'] == 'action_delta_v3_modules'
        assert Path(cfg['train_original_data_path']) == root/'subsets/p050/train'
        runs[variant] = dict(checkpoint=str(path.parent))
    for path in (root/'runs').rglob('result.json'):
        result = json.loads(path.read_text())
        cfg = json.loads((path.parent/'inference_config.json').read_text())
        variant = cfg['context_options']['ablation_variant']
        assert result['complete'] and result['valid_samples'] == 1
        runs[variant]['result'] = str(path)
    assert set(runs) == {'full','no_font','no_diff','no_action'} and all('result' in r for r in runs.values())
    # A checkpoint from another module variant must be rejected before any inference.
    wrong_env = dict(env,CHECKPOINT_PATH=runs['full']['checkpoint'],OUTPUT_DIR=str(root/'wrong_variant'),SKIP_BIFACT='1')
    wrong = subprocess.run(command+['no_action','inference'],env=wrong_env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (root/'wrong_variant.log').write_text(wrong.stdout)
    assert wrong.returncode != 0 and 'ablation_variant' in wrong.stdout
    result = dict(passed=True,synthetic=True,benchmark_scores=False,runs=runs,
                  wrong_variant_checkpoint_rejected=True,mock_bifact_calls=MockBiFact.calls)
    (root/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':main()
