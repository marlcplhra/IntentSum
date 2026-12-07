"""Label-blind OCR corruption after clean action grounding and screen differencing.

Only full initial/new-page OCR blocks are edited. Action headers, sparse same-page
updates, coordinates and labels are immutable. Cross-frame OCR matches propagate
protection of future action targets and task results. No screenshots are modified.
"""
import hashlib
import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from action_delta_v2_context import REGIONS, quote
from source_tokenization import tokenize_sources


@dataclass(frozen=True)
class Settings:
    # Target fraction of trajectories actually augmented in a complete epoch.
    probability: float = .2
    max_page_fraction: float = .1
    # Preserve original evidence by default; explicit weights can reproduce older runs.
    add_probability: float = 1.
    delete_probability: float = 0.
    modify_probability: float = 0.

    def __post_init__(self):
        values = asdict(self)
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
            raise ValueError('OCR augmentation probabilities/fraction must be finite and in [0, 1]')
        if self.max_page_fraction <= 0:
            raise ValueError('OCR augmentation page fraction must be positive')
        if not math.isclose(self.add_probability + self.delete_probability + self.modify_probability, 1.):
            raise ValueError('OCR operation probabilities must sum to one')

    @classmethod
    def from_env(cls):
        return cls(**{key: float(os.environ['OCR_AUG_' + key.upper()])
                      for key in cls.__dataclass_fields__ if 'OCR_AUG_' + key.upper() in os.environ})


# Conservative lexical protection, not a claim of semantic relevance detection.
CRITICAL = re.compile(
    r'\b(?:add|added|remove|removed|delete|deleted|save|saved|send|sent|submit|confirm|'
    r'confirmed|success|successful|successfully|complete|completed|cancel|cancelled|'
    r'payment|paid|checkout|cart|order|ordered|download|upload|install|uninstall|'
    r'play|pause|record|recording|recordings|enable|disable|enabled|disabled|'
    r'on|off|not|no|yes|none|error|failed|failure|warning|allow|deny|permission|'
    r'login|logout|password|account|search|share|open|close|next|back|done|ok)\b', re.I)
SENSITIVE = re.compile(r'\d|@|https?://|www\.|\b\w+\.(?:com|org|net|edu)\b|[$€£¥%]', re.I)
WORDS = re.compile(r'[a-z]+', re.I)


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))


def editable_text(value):
    # General OCR text, including headings and list items. No advertisement whitelist.
    return bool(any(len(word) >= 3 for word in WORDS.findall(value)) and not CRITICAL.search(value)
                and not SENSITIVE.search(value))


def make_plan(row, tokenizer):
    """Find editable full-page lines using observable metadata, never target_intent."""
    cc = row['context_compression']
    events = cc['selected_events']
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def union(a, b):
        parent[find(a)] = find(b)

    for event in events:
        for match in event.get('matches', []):
            union((event['before'], match['before_cell']), (event['after'], match['after_cell']))
    protected, protected_words = set(), set()
    final_obs = next((event['after'] for event in reversed(events) if event.get('after')), None)
    for event in events:
        protected.update(find((event['before'], cell)) for cell in event['target'].get('cell_ids', []))
        for value in (event['target'].get('text'), event.get('typed_text')):
            if value:
                protected_words.update(w.lower() for w in WORDS.findall(value) if len(w) >= 3)
        # Preserve every observed same-page update, including later occurrences of its cells.
        if event['page_kind'] == 'same':
            for rows in event.get('regions', {}).values():
                for line in rows:
                    protected.update(find((event['after'], cell)) for cell in line['cell_ids'])
    initial_obs = cc['selected_pages'][0]['id'] if cc['selected_pages'] else 'empty_initial'
    descriptors = {0: (initial_obs, cc['initial_regions'])}
    descriptors.update({event['index']: (event['after'], event['regions'])
                        for event in events if event['page_kind'] == 'new'})
    lines = row['input_prompt'].split('\n')
    starts = {int(m.group(1)): i for i, line in enumerate(lines)
              if (m := re.match(r'^(\d+)\. ', line))}
    pages = []
    for index, (obs, regions) in descriptors.items():
        cursor = starts[index] + 1
        page = dict(index=index, observation=obs, lines=[], editable=[], tokens=0,
                    region_positions={})
        for region in REGIONS:
            assert lines[cursor] == region + ':', 'Full-page metadata/text mismatch'
            page['region_positions'][region] = cursor
            cursor += 1
            for item in regions[region]:
                assert lines[cursor] == quote(item['text']), 'OCR line metadata/text mismatch'
                tokens = token_count(tokenizer, item['text'])
                entry = dict(line=cursor, text=item['text'], region=region, tokens=tokens,
                             cell_ids=item['cell_ids'], bbox=item['bbox'])
                page['lines'].append(entry)
                page['tokens'] += tokens
                roots = {find((obs, cell)) for cell in item['cell_ids']}
                # Keep actual targets/results, the final screen and OCR within 6% of an action.
                # A title or a distant item on the same row is no longer excluded by location.
                close = any(event['before'] == obs and event.get('xy') and
                            math.hypot(max(item['bbox'][0]-event['xy'][0], 0,
                                            event['xy'][0]-item['bbox'][2]),
                                        max(item['bbox'][1]-event['xy'][1], 0,
                                            event['xy'][1]-item['bbox'][3])) <= .06
                            for event in events)
                if (obs != final_obs and not close and not roots & protected
                        and not protected_words & {w.lower() for w in WORDS.findall(item['text'])}
                        and editable_text(item['text'])):
                    page['editable'].append(entry)
                cursor += 1
            if not regions[region]:
                assert lines[cursor] == 'NONE'
                cursor += 1
        if page['editable']:
            pages.append(page)
    return dict(pages=pages, protected_words=sorted(protected_words))


def modify_char(value, rng):
    # One interior character in an eligible word, with no semantic entity substitution.
    choices = [(m.start(), m.end()) for m in WORDS.finditer(value) if len(m.group()) >= 5]
    if not choices:
        return None
    start, end = rng.choice(choices)
    index = rng.randrange(start + 1, end - 1)
    pairs = {'o': 'c', 'c': 'e', 'e': 'c', 'i': 'l', 'l': 'i', 'm': 'n', 'n': 'm'}
    char = value[index]
    replacement = pairs.get(char.lower(), rng.choice('ceilmn'))
    return value[:index] + (replacement.upper() if char.isupper() else replacement) + value[index+1:]


class AugmentedDataset:
    """Fill an effective epoch quota; seed/epoch/index make resume reproducible."""
    def __init__(self, clean, raw, tokenizer, max_source_length, seed=42, settings=None):
        self.clean = clean
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.seed, self.epoch = seed, 0
        self.settings = settings or Settings.from_env()
        self._epoch_key, self._epoch_rows = None, {}
        self._fits = {}
        self.epoch_summary = {}
        self.plans = [make_plan(raw[i], tokenizer) for i in range(len(raw))]
        donors = {}
        for row, plan in zip(clean.rows, self.plans):
            for page in plan['pages']:
                for line in page['editable']:
                    donors.setdefault(line['text'], dict(text=line['text'], tokens=line['tokens'],
                                                        source=row['traj_path']))
        self.donors = list(donors.values())
        self.summary = dict(trajectories=len(clean), eligible_trajectories=sum(bool(p['pages']) for p in self.plans),
                            donor_lines=len(self.donors), settings=asdict(self.settings),
                            donor_source='selected training trajectories only',
                            budget='sum of content tokens; edits charged max(before, after) per whole line',
                            selection='per-epoch successful-augmentation quota; round(N * probability)',
                            editable_policy='general OCR including headings/list items; protected action/result evidence',
                            donor_candidates_per_attempt=256,
                            final_screen_protected=True)

    def __len__(self):
        return len(self.clean)

    def set_epoch(self, epoch):
        self.epoch = epoch
        key = (epoch, self.settings, self.max_source_length)
        if key == self._epoch_key:
            return
        selected = {}
        target = math.floor(len(self) * self.settings.probability + .5)
        rng = self._rng('epoch_quota')
        indices = [i for i, plan in enumerate(self.plans) if plan['pages']]
        rng.shuffle(indices)
        rejected = Counter()
        for index in indices:
            if len(selected) >= target:
                break
            row = self._try_operations(index)
            if row['augmentation']['applied']:
                selected[index] = row
            else:
                rejected[row['augmentation']['reason']] += 1
        self._epoch_key, self._epoch_rows = key, selected
        self.epoch_summary = dict(epoch=epoch, target=target, prepared=len(selected),
                                  effective_rate=len(selected)/max(1, len(self)),
                                  shortfall=max(0, target-len(selected)), rejected=dict(rejected))

    def _rng(self, *parts):
        key = ':'.join(map(str, (self.seed, self.epoch, *parts)))
        return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big'))

    def _try_operations(self, index):
        """Try enabled operations/pages; never relax evidence or length guards to fill the quota."""
        rng = self._rng(index, 'operation_order')
        weights = {'add': self.settings.add_probability, 'delete': self.settings.delete_probability,
                   'modify': self.settings.modify_probability}
        weights = {op: weight for op, weight in weights.items() if weight > 0}
        pages = list(self.plans[index]['pages'])
        rng.shuffle(pages)
        while weights:
            op = rng.choices(list(weights), weights=list(weights.values()))[0]
            del weights[op]
            for page in pages:
                row = self._augment_once(index, operation=op, page_index=page['index'])
                if row['augmentation']['applied'] or row['augmentation']['reason'] == 'original_truncated':
                    return row
        return row

    def __getitem__(self, index):
        return self.augment(index)

    def augment(self, index, operation=None, preview_seed=None):
        if operation is not None or preview_seed is not None:
            return self._augment_once(index, operation, preview_seed)
        self.set_epoch(self.epoch)
        if index in self._epoch_rows:
            return self._epoch_rows[index]
        return dict(self.clean[index], augmentation=dict(attempted=False, applied=False,
                    operation=None, reason='not_selected_for_epoch', edits=[]))

    def _augment_once(self, index, operation=None, preview_seed=None, page_index=None):
        clean = self.clean[index]
        rng = self._rng(index, preview_seed, operation, page_index)
        info = dict(attempted=True, applied=False, operation=None, edits=[])

        def unchanged(reason):
            return dict(clean, augmentation=dict(info, reason=reason))

        plan = self.plans[index]
        if not plan['pages']:
            return unchanged('no_safe_page')
        fit_key = (index, self.max_source_length)
        if fit_key not in self._fits:
            self._fits[fit_key] = len(self.tokenizer.encode(clean['input_prompt'], verbose=False)) <= self.max_source_length
        if not self._fits[fit_key]:
            return unchanged('original_truncated')
        operation = operation or rng.choices(['add', 'delete', 'modify'], weights=[
            self.settings.add_probability, self.settings.delete_probability,
            self.settings.modify_probability])[0]
        if operation not in {'add', 'delete', 'modify'}:
            raise ValueError(operation)
        page = (rng.choice(plan['pages']) if page_index is None else
                next(page for page in plan['pages'] if page['index'] == page_index))
        budget = math.floor(page['tokens'] * self.settings.max_page_fraction)
        info.update(operation=operation, page_index=page['index'], page_tokens=page['tokens'],
                    token_budget=budget, charged_tokens=0)
        lines = clean['input_prompt'].split('\n')
        replacements, insertions = {}, {}
        candidates = list(page['editable'])
        rng.shuffle(candidates)
        if operation == 'add':
            existing = {line['text'] for line in page['lines']}
            # Avoid shuffling the full training donor pool for every augmented trajectory.
            donors = rng.sample(self.donors, min(256, len(self.donors)))
            for donor in donors:
                if (donor['source'] == clean['traj_path'] or donor['text'] in existing or
                        donor['tokens'] + info['charged_tokens'] > budget or
                        set(plan['protected_words']) & {w.lower() for w in WORDS.findall(donor['text'])}):
                    continue
                anchor = rng.choice(candidates)
                insertions.setdefault(anchor['line'], []).append(quote(donor['text']))
                existing.add(donor['text'])
                info['charged_tokens'] += donor['tokens']
                info['edits'].append(dict(before=None, after=donor['text'], region=anchor['region'],
                                          donor_source=donor['source']))
                if rng.random() < .3:
                    break
        else:
            for item in candidates:
                replacement = None if operation == 'delete' else modify_char(item['text'], rng)
                if operation == 'modify' and (replacement is None or replacement == item['text']
                                               or not editable_text(replacement)):
                    continue
                cost = max(item['tokens'], token_count(self.tokenizer, replacement) if replacement else 0)
                if info['charged_tokens'] + cost > budget:
                    continue
                replacements[item['line']] = quote(replacement) if replacement else None
                info['charged_tokens'] += cost
                info['edits'].append(dict(before=item['text'], after=replacement, region=item['region']))
                if rng.random() < .3:
                    break
        if not info['edits']:
            return unchanged('no_operation_within_budget')
        # A full-page region with all its OCR deleted still explicitly renders NONE.
        for region in REGIONS:
            region_lines = [item for item in page['lines'] if item['region'] == region]
            if region_lines and all(item['line'] in replacements and replacements[item['line']] is None
                                    for item in region_lines):
                replacements[region_lines[0]['line']] = 'NONE'
        output = []
        for number, line in enumerate(lines):
            value = replacements.get(number, line)
            if value is not None:
                output.append(value)
            output.extend(insertions.get(number, []))
        prompt = '\n'.join(output)
        ids = tokenize_sources(self.tokenizer, [prompt], self.max_source_length,
                               return_attention_mask=False, allow_source_truncation=False)['input_ids'][0]
        if len(ids) > self.max_source_length:
            return unchanged('would_truncate_original_evidence')
        if ids == clean['input_ids']:
            return unchanged('no_token_change')
        info.update(applied=True, reason='applied', changed_fraction=info['charged_tokens']/page['tokens'])
        return dict(clean, input_prompt=prompt, input_ids=ids, augmentation=info)

    def export_preview(self, directory, per_operation=10):
        counts = Counter()
        with (Path(directory) / 'ocr_augmentation_preview.jsonl').open('w') as handle:
            for operation in ('add', 'delete', 'modify'):
                if getattr(self.settings, operation + '_probability') <= 0:
                    continue
                for index in range(len(self)):
                    item = self.augment(index, operation=operation, preview_seed=20261111)
                    if not item['augmentation']['applied']:
                        continue
                    handle.write(json.dumps(dict(episode=Path(item['traj_path']).name,
                        before=self.clean[index]['input_prompt'], after=item['input_prompt'],
                        augmentation=item['augmentation']), ensure_ascii=False) + '\n')
                    counts[operation] += 1
                    if counts[operation] >= per_operation:
                        break
        return dict(counts)


def count_batch(counter, augmentations):
    for info in augmentations:
        counter['seen'] += 1
        counter['attempted'] += int(info['attempted'])
        counter['applied'] += int(info['applied'])
        counter['reason_' + info['reason']] += 1
        if info['applied']:
            counter['applied_' + info['operation']] += 1
            counter['charged_tokens'] += info['charged_tokens']
            counter['page_tokens'] += info['page_tokens']
