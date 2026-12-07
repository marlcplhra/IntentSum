"""Freeze nested Android Control subsets; model inputs and native splits stay intact.

Only app identity, trajectory length and TYPE presence determine sampling. No
goal text, validation/test score or model prediction participates in selection.
The complete ordering is independent of requested percentages, so adding a new
percentage never changes an existing subset. Screenshots/OCR are not copied.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT / 'intentsum/src/data/ac_scale_s42'
DEFAULT_PACKAGES = None
VERSION = 'nested_app_length_type_v1'
DEFAULT_PERCENTAGES = (10, 25, 50, 100)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def freeze(path, data):
    """Idempotent writes; never replace an existing incompatible experiment."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Frozen file differs: {path}; use a new output root')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against concurrent preparation processes.
    with path.open('xb') as f:
        f.write(data)


def link(path, target):
    path, target = Path(path), Path(target).resolve(strict=True)
    if path.is_symlink():
        if path.resolve() != target:
            raise ValueError(f'Wrong symlink: {path}')
    elif path.exists():
        raise ValueError(f'Expected a symlink, found existing path: {path}')
    else:
        path.symlink_to(target, target_is_directory=True)


def inspect_split(root):
    rows, empty = [], []
    for episode in sorted(Path(root).iterdir()):
        if not episode.is_dir():
            continue
        files = sorted(episode.glob('*.json'))
        if not files:
            continue
        if len(files) != 1:
            raise ValueError(f'Expected one trajectory JSON: {episode}')
        raw = files[0].read_bytes()
        steps = json.loads(raw)
        if not isinstance(steps, list):
            raise ValueError(f'Invalid steps: {files[0]}')
        if not steps:
            empty.append(episode.name)
            continue
        rows.append(dict(episode=episode.name, json_file=files[0].name,
                         json_sha256=sha(raw), steps=len(steps),
                         has_type=any(s.get('action_type') == 'input_text' for s in steps)))
    if not rows:
        raise ValueError(f'Empty split: {root}')
    return rows, empty


def inventory(source_root, packages_path):
    source_root = Path(source_root).resolve(strict=True)
    packages_raw = Path(packages_path).read_bytes()
    packages = json.loads(packages_raw)
    lookup = {r['episode']: r for r in packages}
    if len(lookup) != len(packages):
        raise ValueError('Duplicate episode in package metadata')
    splits, empty = {}, {}
    for split in ('train', 'validation', 'test'):
        splits[split], empty[split] = inspect_split(source_root / split)
    if set(lookup) != {r['episode'] for r in splits['train']}:
        raise ValueError('Package metadata must cover exactly the effective training split')
    for row in splits['train']:
        app = lookup[row['episode']]
        if app['steps'] != row['steps']:
            raise ValueError(f'Stale package metadata: {row["episode"]}')
        # Keep every valid trajectory; absent foreground identity forms its own
        # stratum instead of silently dropping rare/system-only interactions.
        row['app'] = app.get('dominant_package') or '__unknown_app__'
    ids = [{r['episode'] for r in rows} for rows in splits.values()]
    if any(ids[i] & ids[j] for i in range(3) for j in range(i+1, 3)):
        raise ValueError('Native split episode IDs overlap')
    return dict(source_root=str(source_root), packages_sha256=sha(packages_raw),
                splits=splits, excluded_empty_episodes=empty)


def balanced_keys(counts, seed, salt):
    """Largest proportional deficit, seeded deterministic tie-breaking.

    Each prefix approximates the original class proportions. Exhausted classes
    cannot be picked. Integer arithmetic avoids platform rounding differences.
    """
    keys = sorted(counts, key=lambda k: sha(f'{seed}|{salt}|{k}'.encode()))
    counts = {k: counts[k] for k in keys if counts[k] > 0}
    keys = list(counts)
    total = sum(counts.values())
    used = Counter()
    for position in range(1, total+1):
        key = max(keys, key=lambda k: position*counts[k]-total*used[k])
        yield key
        used[key] += 1
        if used[key] == counts[key]:
            keys.remove(key)


def build_order(rows, seed=42, min_app_size=40):
    by_app = defaultdict(list)
    lengths = sorted(r['steps'] for r in rows)
    edges = (lengths[(len(lengths)-1)//3], lengths[2*(len(lengths)-1)//3])
    def rank(row):
        return sha(f'{seed}|episode|{row["episode"]}'.encode())
    for row in rows:
        by_app[row['app']].append(row)
    within = {}
    for app, members in by_app.items():
        if len(members) < min_app_size:
            within[app] = [r['episode'] for r in sorted(members, key=rank)]
            continue
        buckets = defaultdict(list)
        for row in members:
            band = sum(row['steps'] > edge for edge in edges)
            buckets[(band, row['has_type'])].append(row)
        for key in buckets:
            buckets[key].sort(key=rank)
        used = Counter()
        selected = []
        for key in balanced_keys({k: len(v) for k, v in buckets.items()}, seed, app):
            selected.append(buckets[key][used[key]]['episode'])
            used[key] += 1
        within[app] = selected
    used = Counter()
    order = []
    for app in balanced_keys({k: len(v) for k, v in by_app.items()}, seed, 'apps'):
        order.append(within[app][used[app]])
        used[app] += 1
    return order, dict(version=VERSION, seed=seed, min_app_size=min_app_size,
                      length_tercile_upper_edges=list(edges),
                      rare_app_policy='proportional quota; no minimum one-per-app',
                      missing_app_policy='retain in __unknown_app__ stratum',
                      secondary_strata='length tercile x has_TYPE within apps of at least min_app_size',
                      order_policy='largest proportional deficit; SHA256 seeded ties and within-cell order')


def subset_size(n, percent):
    if isinstance(percent, bool) or not isinstance(percent, int) or not 1 <= percent <= 100:
        raise ValueError('Percentage must be an integer from 1 to 100')
    return max(1, (n*percent+50)//100)


def describe(rows):
    lengths = sorted(r['steps'] for r in rows)
    def counts(key):
        return dict(sorted(Counter(key(r) for r in rows).items()))
    return dict(n=len(rows), app_counts=counts(lambda r:r['app']),
                app_coverage=len({r['app'] for r in rows}),
                has_type_count=sum(r['has_type'] for r in rows),
                has_type_fraction=mean(r['has_type'] for r in rows),
                step_mean=mean(lengths), step_p50=lengths[(len(lengths)-1)//2],
                step_p90=lengths[int((len(lengths)-1)*.9)], step_max=max(lengths),
                step_bins=counts(lambda r:'1-4' if r['steps'] <= 4 else '5-6' if r['steps'] <= 6 else '7-10' if r['steps'] <= 10 else '11+'))


def materialize(root, inv, order, config, percentages):
    root = Path(root).resolve()
    inv_raw, order_raw = json_bytes(inv), json_bytes(order)
    collection = dict(sampler=config, inventory_sha256=sha(inv_raw), order_sha256=sha(order_raw),
                      counts={k:len(v) for k,v in inv['splits'].items()})
    collection_raw = json_bytes(collection)
    freeze(root/'collection.json', collection_raw)
    freeze(root/'inventory.json', inv_raw)
    freeze(root/'order.json', order_raw)
    lookup = {r['episode']: r for r in inv['splits']['train']}
    source = Path(inv['source_root'])
    for percent in sorted(set(percentages)):
        n = subset_size(len(order), percent)
        ids = sorted(order[:n])
        subset = root/f'p{percent:03d}'
        manifest = dict(percent=percent, train_count=n, collection_sha256=sha(collection_raw),
                        train_episodes=ids, train_ids_sha256=sha(('\n'.join(ids)+'\n').encode()),
                        source_root=str(source), source_inventory_sha256=sha(inv_raw),
                        sampling_seed=config['seed'],
                        validation_count=len(inv['splits']['validation']), test_count=len(inv['splits']['test']))
        freeze(subset/'manifest.json', json_bytes(manifest))
        freeze(subset/'train_ids.txt', ('\n'.join(ids)+'\n').encode())
        (subset/'train').mkdir(exist_ok=True)
        for episode in ids:
            link(subset/'train'/episode, source/'train'/episode)
        for split in ('validation', 'test'):
            link(subset/split, source/split)
        stats = describe([lookup[e] for e in ids])
        freeze(subset/'distribution.json', json_bytes(stats))
    return collection


def verify(root, percentages=None):
    root = Path(root).resolve()
    collection_raw = (root/'collection.json').read_bytes()
    collection = json.loads(collection_raw)
    inv_raw, order_raw = (root/'inventory.json').read_bytes(), (root/'order.json').read_bytes()
    if sha(inv_raw) != collection['inventory_sha256'] or sha(order_raw) != collection['order_sha256']:
        raise ValueError('Frozen inventory/order checksum mismatch')
    inv, order = json.loads(inv_raw), json.loads(order_raw)
    train = {r['episode']:r for r in inv['splits']['train']}
    if len(order) != len(train) or set(order) != set(train):
        raise ValueError('Order must contain every training episode exactly once')
    source = Path(inv['source_root'])
    requested = sorted(set(percentages)) if percentages else sorted(int(p.parent.name[1:]) for p in root.glob('p[0-9][0-9][0-9]/manifest.json'))
    checked = set()
    report = []
    for percent in requested:
        n = subset_size(len(order), percent)
        subset = root/f'p{percent:03d}'
        manifest = read_json(subset/'manifest.json')
        expected = sorted(order[:n])
        if (manifest['collection_sha256'] != sha(collection_raw) or manifest['train_episodes'] != expected
                or manifest['train_count'] != n or manifest['percent'] != percent
                or manifest['source_inventory_sha256'] != sha(inv_raw)):
            raise ValueError(f'Subset manifest mismatch: {subset}')
        ids_raw = (subset/'train_ids.txt').read_bytes()
        if ids_raw != ('\n'.join(expected)+'\n').encode() or sha(ids_raw) != manifest['train_ids_sha256']:
            raise ValueError(f'Subset ID list mismatch: {subset}')
        if {p.name for p in (subset/'train').iterdir()} != set(expected):
            raise ValueError(f'Extra/missing training entries: {subset}')
        for episode in expected:
            p = subset/'train'/episode
            if not p.is_symlink() or p.resolve(strict=True) != (source/'train'/episode).resolve(strict=True):
                raise ValueError(f'Incorrect training link: {p}')
        for split in ('validation', 'test'):
            p = subset/split
            if not p.is_symlink() or p.resolve(strict=True) != (source/split).resolve(strict=True):
                raise ValueError(f'Incorrect evaluation split: {p}')
        checked.update(expected)
        report.append(dict(percent=percent, n=n, root=str(subset)))
    # Check source trajectory contents, including fixed validation/test splits.
    for split, rows in inv['splits'].items():
        for row in rows:
            if split == 'train' and row['episode'] not in checked:
                continue
            p = source/split/row['episode']/row['json_file']
            if sha(p.read_bytes()) != row['json_sha256']:
                raise ValueError(f'Source trajectory changed: {p}')
        if split != 'train':
            current, _ = inspect_split(source/split)
            if current != rows:
                raise ValueError(f'Evaluation split membership changed: {split}')
    return report


def write_report(root, token_reference=None):
    root = Path(root)
    inv = read_json(root/'inventory.json')
    base = describe(inv['splits']['train'])
    references = {}
    if token_reference:
        with gzip.open(token_reference, 'rt') as f:
            for line in f:
                row = json.loads(line)
                references[Path(row['traj_path']).name] = row['full_lengths']['grid2']
        if set(references) != {r['episode'] for r in inv['splits']['train']}:
            raise ValueError('Historical token lengths do not match training IDs')
    rows = []
    for path in sorted(root.glob('p[0-9][0-9][0-9]/manifest.json')):
        m = read_json(path); d = read_json(path.parent/'distribution.json')
        n = d['n']
        row = dict(percent=m['percent'], n=n, apps=d['app_coverage'],
                   type_pct=100*d['has_type_fraction'], mean_steps=d['step_mean'],
                   steps_p90=d['step_p90'], long_11_plus_pct=100*d['step_bins'].get('11+',0)/n,
                   app_total_variation=.5*sum(abs(d['app_counts'].get(k,0)/n-v/base['n']) for k,v in base['app_counts'].items()))
        if references:
            lengths = [references[e] for e in m['train_episodes']]
            row.update(reference_grid2_mean_tokens=mean(lengths), reference_grid2_over4096_pct=100*sum(v>4096 for v in lengths)/n)
        rows.append(row)
    report = dict(baseline=base, subsets=rows,
                  token_reference_note='Historical v3+grid2 BEFORE native TYPE insertion; audit only, never used to sample' if references else None,
                  token_reference_sha256=sha(Path(token_reference).read_bytes()) if references else None)
    # Derived reports may be refreshed when an additional percentage is prepared.
    (root/'distribution_report.json').write_bytes(json_bytes(report))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (root/'distribution_report.csv').write_text(stream.getvalue())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=PROJECT/'Android-Control')
    parser.add_argument('--packages', type=Path, default=DEFAULT_PACKAGES)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--percentages', type=int, nargs='+')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-app-size', type=int, default=40)
    parser.add_argument('--token-reference', type=Path, help='Optional historical train.jsonl.gz, used only for token-length audit')
    parser.add_argument('--verify', action='store_true', help='Verify frozen manifests, links and source JSON; do not resample')
    args = parser.parse_args()
    if args.percentages:
        for p in args.percentages: subset_size(1,p)
    if args.min_app_size < 1:
        parser.error('min-app-size must be positive')
    if args.verify:
        report = verify(args.output_root,args.percentages)
    else:
        if args.packages is None:
            parser.error("--packages is required to create new subsets; use tools/prepare_release_data.py to restore the provided subsets")
        inv = inventory(args.source_root,args.packages)
        order,config = build_order(inv['splits']['train'],args.seed,args.min_app_size)
        materialize(args.output_root,inv,order,config,args.percentages or DEFAULT_PERCENTAGES)
        verify(args.output_root)
        report = write_report(args.output_root,args.token_reference)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
