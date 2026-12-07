"""Exercise the one-click pipeline with real CPU OCR, tiny T5, and local mock BiFact.

The synthetic task labels and mock scores are integration fixtures, never
benchmark measurements. Original data, OCR caches, and model files stay intact.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer


class MockBiFact(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        type(self).calls += 1
        if request.get('response_format'):
            content = json.dumps(dict(
                expert_fact_coverage=[dict(fact='Synthetic fixture', label='M', reasoning='Mock integration response')],
                predicted_fact_accuracy=[dict(fact='Synthetic fixture', label='M', reasoning='Mock integration response')]))
        else:
            content = 'Synthetic fixture'
        body = json.dumps(dict(id='mock-integration', object='chat.completion', created=0,
                              model='mock-bifact', choices=[dict(index=0, finish_reason='stop',
                              message=dict(role='assistant', content=content))])).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', type=Path, default=project / 'output/action_delta_v1_20261030/pipeline_smoke')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = T5Tokenizer.from_pretrained(str(project.parent / 'LLM/flan-t5-base'), local_files_only=True)
    model_root = root / 'tiny_model'
    tokenizer.save_pretrained(model_root)
    T5ForConditionalGeneration(T5Config(
        vocab_size=len(tokenizer), d_model=16, d_ff=32, num_layers=1,
        num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )).save_pretrained(model_root)
    source = project / 'Android-Control/validation/episode_5532'
    for split, identifiers in [('train', [1, 2]), ('validation', [3]), ('test', [4])]:
        for identifier in identifiers:
            name = f'episode_{identifier}'
            episode = root / 'data' / split / name
            episode.mkdir(parents=True, exist_ok=True)
            for i in range(2):
                shutil.copy2(source / f'episode_5532_{i}.png', episode / f'{name}_{i}.png')
            (episode / f'{name}.json').write_text(json.dumps([dict(
                step_id=0, action_type='click', action_x=540, action_y=1083,
                image_path=f'{name}/{name}_0.png', cleaned_intent='Fixture; Open the synthetic list.',
            )]))
    server = ThreadingHTTPServer(('127.0.0.1', 0), MockBiFact)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    environment = dict(os.environ, PYTHON=sys.executable, MODEL=str(model_root), CONTEXT_MODE='action_delta',
                       DATA_ROOT=str(root / 'data'), OCR_ROOT=str(root / 'ocr'),
                       OUTPUT_DIR=str(root / 'run'), CKPT_BASE=str(root / 'checkpoints'),
                       BIFACT_API_KEY='local-mock', BIFACT_MODEL='mock-bifact',
                       BIFACT_BASE_URL=f'http://127.0.0.1:{server.server_port}/v1',
                       BIFACT_CONFIG=str(root / 'no_external_config.sh'),
                       NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
                       OCR_DEVICE='cpu', CPU_TRAIN='1', EVIDENCE_WORKERS='2',
                       OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                       MAX_SOURCE_LENGTH='512', MAX_TARGET_LENGTH='16',
                       MICRO_BATCH_SIZE='1', GRADIENT_ACCUMULATION_STEPS='1',
                       EPOCHS='1', PATIENCE='1', GRADIENT_CHECKPOINTING='0', SAMPLE_COUNT='1',
                       SKIP_BIFACT='0', BIFACT_MAX_WORKERS='1')
    try:
        subprocess.run(['bash', str(project / 'intentsum/new_10_30/run.sh'), 'android_control', 'all'],
                       env=environment, check=True)
    finally:
        server.shutdown()
    result = json.loads((root / 'run/result.json').read_text())
    predictions = json.loads((root / 'run/predictions.json').read_text())
    assert result['complete'] and result['valid_samples'] == 1
    assert len(predictions) == 1 and predictions[0]['context_compression']['version'] == 'action_delta_v1'
    assert MockBiFact.calls >= 2
    summary = dict(passed=True, real_cpu_ocr_frames=8, tiny_t5_training_epochs=1,
                   predictions=len(predictions), bifact_mock_calls=MockBiFact.calls,
                   benchmark_metrics=False, result=str(root / 'run/result.json'))
    (root / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
