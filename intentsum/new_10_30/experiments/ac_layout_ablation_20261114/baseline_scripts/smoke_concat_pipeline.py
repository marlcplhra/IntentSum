"""Test cached OCR -> tiny T5 training/inference -> local mock BiFact.

No OCR engine or external evaluator runs. The scores are integration fixtures,
never benchmark results. Existing screenshots and OCR JSON are copied verbatim.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from smoke_action_delta_pipeline import MockBiFact


def main():
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', type=Path,
                        default=project / 'output/concat_baseline_20261031/pipeline_smoke')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    tokenizer = T5Tokenizer.from_pretrained(str(project.parent / 'LLM/flan-t5-base'), local_files_only=True)
    model_root = root / 'tiny_model'
    tokenizer.save_pretrained(model_root)
    T5ForConditionalGeneration(T5Config(
        vocab_size=len(tokenizer), d_model=16, d_ff=32, num_layers=1,
        num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )).save_pretrained(model_root)
    source = project / 'Android-Control/validation/episode_5532'
    source_ocr = project / 'Android-Control-ocr-results-action-delta-960max/validation/episode_5532'
    for split, identifiers in [('train', [1, 2]), ('validation', [3]), ('test', [4])]:
        for identifier in identifiers:
            name = f'episode_{identifier}'
            episode = root / 'data' / split / name
            target_ocr = root / 'ocr' / split / name
            episode.mkdir(parents=True, exist_ok=True)
            target_ocr.mkdir(parents=True, exist_ok=True)
            for i in range(2):
                shutil.copy2(source / f'episode_5532_{i}.png', episode / f'{name}_{i}.png')
                shutil.copy2(source_ocr / f'episode_5532_{i}_res.json', target_ocr / f'{name}_{i}_res.json')
            (episode / f'{name}.json').write_text(json.dumps([dict(
                step_id=0, action_type='click', action_x=540, action_y=1083,
                image_path=f'{name}/{name}_0.png', cleaned_intent='Fixture; Open the synthetic list.',
            )]))
    MockBiFact.calls = 0
    server = ThreadingHTTPServer(('127.0.0.1', 0), MockBiFact)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    environment = dict(os.environ, PYTHON=sys.executable, MODEL=str(model_root),
                       DATA_ROOT=str(root / 'data'), OCR_ROOT=str(root / 'ocr'),
                       OUTPUT_DIR=str(root / 'run'), CKPT_BASE=str(root / 'checkpoints'),
                       CONCAT_CACHE_DIR=str(root / 'concat_cache'),
                       BIFACT_API_KEY='local-mock', BIFACT_MODEL='mock-bifact',
                       BIFACT_BASE_URL=f'http://127.0.0.1:{server.server_port}/v1',
                       BIFACT_CONFIG=str(root / 'no_external_config.sh'),
                       NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
                       CPU_TRAIN='1', EVIDENCE_WORKERS='2', OCR_THRESH='0.0',
                       OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                       MAX_SOURCE_LENGTH='128', MAX_TARGET_LENGTH='16',
                       MICRO_BATCH_SIZE='1', GRADIENT_ACCUMULATION_STEPS='2',
                       EPOCHS='1', PATIENCE='1', GRADIENT_CHECKPOINTING='0', SAMPLE_COUNT='1',
                       SKIP_BIFACT='0', BIFACT_MAX_WORKERS='1')
    launcher = str(project / 'intentsum/concat_baseline/run.sh')
    try:
        subprocess.run(['bash', launcher, 'android_control', 'all', '--eval-steps', '1'],
                       env=environment, check=True)
        checkpoint = next((root / 'checkpoints').glob('*/best_model.pth'))
        separate = dict(environment, CHECKPOINT_PATH=str(checkpoint), OUTPUT_DIR=str(root / 'inference'))
        subprocess.run(['bash', launcher, 'android_control', 'inference'], env=separate, check=True)
        subprocess.run(['bash', launcher, 'android_control', 'evaluate'], env=separate, check=True)
        mismatch = subprocess.run(['bash', launcher, 'android_control', 'inference'],
                                  env=dict(separate, OCR_THRESH='0.8'), capture_output=True, text=True)
        assert mismatch.returncode != 0 and 'Inference settings do not match' in (mismatch.stdout + mismatch.stderr)
    finally:
        server.shutdown()
    result = json.loads((root / 'run/result.json').read_text())
    predictions = json.loads((root / 'run/predictions.json').read_text())
    other_predictions = json.loads((root / 'inference/predictions.json').read_text())
    assert result['complete'] and result['valid_samples'] == 1
    assert len(predictions) == 1 and predictions[0]['context_compression']['version'] == 'concat_v1'
    assert predictions == other_predictions
    assert MockBiFact.calls >= 4
    assert (checkpoint.parent / 'last_checkpoint.pt').is_file()
    summary = dict(passed=True, ocr_engine_calls=0, reused_ocr_frames=8, tiny_t5_training_epochs=1,
                   standalone_inference_matches=True, inference_mismatch_rejected=True,
                   predictions=len(predictions), bifact_mock_calls=MockBiFact.calls,
                   benchmark_metrics=False, result=str(root / 'run/result.json'))
    (root / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
