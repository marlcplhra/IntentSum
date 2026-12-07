"""Freeze the module-ablation experiment from the approved layout baseline."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
RUNTIME = HERE/'runtime'
BASELINE = HERE/'baseline_scripts'
SOURCE = HERE.parent/'ac_layout_ablation_20261114'/'baseline_scripts'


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
        expected = json.loads((SOURCE.parent/'source_manifest.json').read_text())['baseline']
        for name, sha in expected.items():
            if digest(SOURCE/name) != sha:
                raise ValueError(f'Baseline source checksum differs: {SOURCE/name}')
        for source in sorted(SOURCE.iterdir()):
            if source.is_file() and source.suffix in ('.py', '.sh'):
                freeze(BASELINE/source.name, source.read_bytes())
    dispatch = {'train_text_t5_only_ocr.py', 'OCRTextGUITrajectoryDataset.py',
                'source_tokenization.py', 'precompute_evidence.py', 'run_action_delta.sh'}
    for source in sorted(BASELINE.iterdir()):
        if not source.is_file():
            continue
        raw = source.read_bytes()
        if source.name in dispatch:
            raw = raw.replace(b'action_delta_v3_grid2_type', b'action_delta_v3_modules')
        if source.name == 'run_action_delta.sh':
            raw = raw.replace(b'${SCRIPT_DIR}/../..', b'${SCRIPT_DIR}/../../../../..')
            raw = raw.replace(b'Method=v3 + grid2 + native TYPE only;', b'Method=module ablation ${AC_MODULE_VARIANT}; base=v3+3x2;')
            raw = raw.replace(b'historical v3 targets/font/page decisions and at TOP/MIDDLE/BOTTOM LEFT/RIGHT wording retained',
                              b'module flags recorded in context configuration; preserve prefix and trajectory tail')
            raw = raw.replace(b'applied after screen diff', b'applied to selected screen contents before grid rendering')
        freeze(RUNTIME/source.name, raw)
    for kind in ('cache',):
        raw = (BASELINE/f'action_delta_v3_grid2_type_{kind}.py').read_bytes()
        raw = raw.replace(b'action_delta_v3_grid2_type', b'action_delta_v3_modules')
        raw = raw.replace(b'ACTION_DELTA_V3_GRID2_TYPE_CACHE_DIR', b'ACTION_DELTA_V3_MODULES_CACHE_DIR')
        raw = raw.replace(b'V3 + grid2 + native TYPE', b'V3 module ablation')
        freeze(RUNTIME/f'action_delta_v3_modules_{kind}.py', raw)
    raw = (BASELINE/'export_action_delta_v3_grid2_type_samples.py').read_bytes()
    freeze(RUNTIME/'export_action_delta_v3_modules_samples.py',
           raw.replace(b'action_delta_v3_grid2_type', b'action_delta_v3_modules'))
    manifest = dict(base_method='action_delta_v3_grid2_type',
                    base_experiment='layout_grid_fulltrain_20261110/full_grid2_test',
                    variants=['full','no_font','no_diff','no_action'],truncation_policy='preserve_prefix_keep_tail',
                    baseline_snapshot='ac_layout_ablation_20261114/baseline_scripts',
                    baseline={p.name:digest(p) for p in sorted(BASELINE.iterdir()) if p.is_file()},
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
    print('Verified frozen module-ablation runtime: full / no_font / no_diff / no_action; protected prefix + tail')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    verify() if args.verify else prepare()
