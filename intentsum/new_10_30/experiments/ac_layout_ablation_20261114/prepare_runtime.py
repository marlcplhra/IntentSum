"""Freeze this experiment's runtime; verify its manifest before every launch."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
RUNTIME = HERE/'runtime'
BASELINE = HERE/'baseline_scripts'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Existing frozen source differs: {path}')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def prepare():
    if not BASELINE.exists():
        for source in sorted((PROJECT/'intentsum/scripts').iterdir()):
            if source.is_file() and source.suffix in ('.py', '.sh'):
                freeze(BASELINE/source.name, source.read_bytes())
    dispatch = {'train_text_t5_only_ocr.py', 'OCRTextGUITrajectoryDataset.py',
                'source_tokenization.py', 'precompute_evidence.py', 'run_action_delta.sh'}
    for source in sorted(BASELINE.iterdir()):
        raw = source.read_bytes()
        if source.name in dispatch:
            raw = raw.replace(b'action_delta_v3_grid2_type', b'action_delta_v3_layout_type')
        if source.name == 'run_action_delta.sh':
            raw = raw.replace(b'${SCRIPT_DIR}/../..', b'${SCRIPT_DIR}/../../../../..')
            raw = raw.replace(b'Method=v3 + grid2 + native TYPE only;', b'Method=v3 + layout ${AC_LAYOUT} + native TYPE;')
            raw = raw.replace(b'historical v3 targets/font/page decisions and at TOP/MIDDLE/BOTTOM LEFT/RIGHT wording retained',
                              b'v3 targets/font/page decisions retained; explicit positions follow selected layout')
        freeze(RUNTIME/source.name, raw)
    for kind in ('cache',):
        raw = (BASELINE/f'action_delta_v3_grid2_type_{kind}.py').read_bytes()
        raw = raw.replace(b'action_delta_v3_grid2_type', b'action_delta_v3_layout_type')
        raw = raw.replace(b'ACTION_DELTA_V3_GRID2_TYPE_CACHE_DIR', b'ACTION_DELTA_V3_LAYOUT_TYPE_CACHE_DIR')
        raw = raw.replace(b'V3 + grid2 + native TYPE', b'V3 + layout + native TYPE')
        freeze(RUNTIME/f'action_delta_v3_layout_type_{kind}.py', raw)
    raw = (BASELINE/'export_action_delta_v3_grid2_type_samples.py').read_bytes()
    freeze(RUNTIME/'export_action_delta_v3_layout_type_samples.py',
           raw.replace(b'action_delta_v3_grid2_type', b'action_delta_v3_layout_type'))
    manifest = dict(base_method='action_delta_v3_grid2_type',
                    base_experiment='layout_grid_fulltrain_20261110/full_grid2_test',
                    variants=['none','3x1','3x2','3x3'],
                    baseline={p.name:digest(p) for p in sorted(BASELINE.iterdir())},
                    runtime={p.name:digest(p) for p in sorted(RUNTIME.iterdir()) if p.is_file()})
    # The authored renderer is frozen together with the generated integration.
    freeze(HERE/'source_manifest.json', (json.dumps(manifest, indent=2, sort_keys=True)+'\n').encode())
    verify()


def verify():
    manifest = json.loads((HERE/'source_manifest.json').read_text())
    for group, folder in [('baseline', BASELINE), ('runtime', RUNTIME)]:
        if {p.name for p in folder.iterdir() if p.is_file()} != set(manifest[group]):
            raise ValueError(f'Frozen {group} source file list changed')
        for name, expected in manifest[group].items():
            if digest(folder/name) != expected:
                raise ValueError(f'Frozen source checksum differs: {folder/name}')
    print('Verified frozen layout-ablation runtime: none / 3x1 / 3x2 / 3x3')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    verify() if args.verify else prepare()
