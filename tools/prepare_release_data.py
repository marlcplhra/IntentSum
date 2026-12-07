#!/usr/bin/env python3
"""Restore annotation archives and frozen split membership at the checkout path."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import os
import tarfile

REPOSITORY = Path(__file__).resolve().parents[1]


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode()


def write_once(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f'Existing data differs; refusing to overwrite: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def relative_link(path, target):
    if not target.is_dir():
        raise FileNotFoundError(target)
    if path.is_symlink():
        if path.resolve() != target.resolve():
            raise FileExistsError(f'Unexpected link: {path}')
        return
    if path.exists():
        raise FileExistsError(f'Expected a split link: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(os.path.relpath(target, path.parent), target_is_directory=True)


def restore_archive(record, target):
    archive = REPOSITORY / record['path']
    if hashlib.sha256(archive.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(f'Archive checksum mismatch: {archive}')
    count = 0
    with tarfile.open(archive, 'r:gz') as handle:
        for member in handle:
            relative = PurePosixPath(member.name)
            if not member.isfile() or relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unexpected archive member: {member.name}')
            destination = target.joinpath(*relative.parts)
            if not destination.resolve().is_relative_to(target):
                raise ValueError(f'Path escapes data root: {member.name}')
            raw = handle.extractfile(member).read()
            if record['dataset'] == 'memgui3k':
                value = json.loads(raw)
                if relative.name == 'input.json':
                    value['image_root'] = str(target/'MemGUI-Agent/data/MemGUI-3K/images')
                    raw = json_bytes(value)
                elif relative.name == 'manifest.json':
                    value['source_root'] = str(target/'MemGUI-Agent/data/MemGUI-3K')
                    raw = json_bytes(value)
            write_once(destination, raw)
            count += 1
    if count != record['files']:
        raise ValueError(f'Archive file count mismatch: {archive}')
    print(f"Restored {record['dataset']}: {count} annotation files")


def restore_memgui_links(target):
    root = target/'intentsum/datasets/memgui3k'
    manifest = json.loads((root/'manifest.json').read_text())
    episodes = set()
    for split, rows in manifest['splits'].items():
        for row in rows:
            episode = row['episode_id']
            relative_link(root/split/episode, root/'episodes'/episode)
            episodes.add(episode)
    for episode in sorted(episodes):
        relative_link(root/'all'/episode, root/'episodes'/episode)
    print('Restored MemGUI-3K split links (relative paths)')


def restore_ac_subsets(target):
    spec = importlib.util.spec_from_file_location(
        'release_ac_scale', REPOSITORY/'intentsum/scripts/prepare_ac_data_scale.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    template = REPOSITORY/'data/splits/ac_scale_s42'
    collection_raw = (template/'collection.json').read_bytes()
    collection = json.loads(collection_raw)
    inventory_raw = (template/'inventory.json').read_bytes()
    order_raw = (template/'order.json').read_bytes()
    for raw, key in ((inventory_raw, 'inventory_sha256'), (order_raw, 'order_sha256')):
        if hashlib.sha256(raw).hexdigest() != collection[key]:
            raise ValueError(f'Frozen split template failed checksum: {key}')
    inventory, order = json.loads(inventory_raw), json.loads(order_raw)
    inventory['source_root'] = str(target/'Android-Control')
    percentages = sorted(int(p.name[1:]) for p in template.glob('p[0-9][0-9][0-9]'))
    root = target/'intentsum/new_10_30/data/ac_scale_s42'
    module.materialize(root, inventory, order, collection['sampler'], percentages)
    module.verify(root, percentages)
    for percent in percentages:
        name = f'p{percent:03d}/train_ids.txt'
        if (root/name).read_bytes() != (template/name).read_bytes():
            raise ValueError(f'Frozen training membership changed: {name}')
    print('Verified AC subsets: original order, membership, and trajectory hashes retained')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPOSITORY,
                        help='Destination workspace; defaults to this checkout')
    parser.add_argument('--datasets', nargs='+', choices=['android_control','aitz','memgui3k'],
                        default=['android_control','aitz','memgui3k'])
    args = parser.parse_args()
    target = args.root.resolve()
    target.mkdir(parents=True, exist_ok=True)
    records = json.loads((REPOSITORY/'data/annotations/manifest.json').read_text())
    for record in records:
        if record['dataset'] in args.datasets:
            restore_archive(record, target)
    if 'memgui3k' in args.datasets:
        restore_memgui_links(target)
    if 'android_control' in args.datasets:
        restore_ac_subsets(target)
    print('Screenshots are not bundled. See data/README.md before running OCR.')


if __name__ == '__main__':
    main()
