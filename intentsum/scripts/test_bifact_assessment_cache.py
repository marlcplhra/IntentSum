"""Offline checks for paid-call deduplication and frozen-score integrity."""
import concurrent.futures
import copy
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import reevaluate_bifact_cached as evaluator


class FakeClient:
    def __init__(self, values):
        self.values = values
        self.calls = 0
        self.lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        with self.lock:
            value = self.values[min(self.calls, len(self.values) - 1)]
            self.calls += 1
        if isinstance(value, Exception):
            raise value
        content = json.dumps(value)
        raw = {'id': f'test-{self.calls}', 'choices': [
            {'finish_reason': 'stop', 'message': {'content': content}}]}
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',
            message=SimpleNamespace(content=content))], model_dump=lambda **kw: raw)


class AssessmentCacheTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.item = {'gold': 'Open gallery', 'pred': 'Open gallery', 'gold_facts': ['Open gallery']}
        self.key = evaluator.sha(self.item)
        self.profile = {'request_parameters': evaluator.REQUEST_PARAMETERS,
            'system_prompt': 'Judge', 'assessment_prompt': '{gold_intent};{predicted_intent};{expert_facts_list}',
            'parser_version': evaluator.PARSER_VERSION}
        self.protocol = {'profile': self.profile, 'profile_sha256': evaluator.sha(self.profile),
            'cache_directory': self.directory.name, 'max_attempts_per_cell': 3}
        self.answer = {'expert_fact_coverage': [{'fact': 'Open gallery', 'label': 'C'}],
            'predicted_fact_accuracy': [{'fact': 'Open gallery', 'label': 'C'}]}

    def assess(self, client, rep=1):
        return evaluator.assess(client, self.protocol, self.key, self.item, rep)

    def test_concurrent_shared_input_calls_once(self):
        client = FakeClient([self.answer])
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: self.assess(client), range(12)))
        self.assertEqual(client.calls, 1)
        self.assertEqual(sum(r[3] for r in results), 11)

    def test_replicates_independent_then_resume_without_calls(self):
        client = FakeClient([self.answer])
        for rep in (1, 2, 3): self.assess(client, rep)
        for rep in (1, 2, 3): self.assess(client, rep)
        self.assertEqual(client.calls, 3)

    def test_valid_zero_score_is_cached_without_retry(self):
        answer = copy.deepcopy(self.answer)
        for field in answer:
            answer[field][0]['label'] = 'M'
        client = FakeClient([answer, self.answer])
        self.assess(client); self.assess(client)
        self.assertEqual(client.calls, 1)
        record = evaluator.read(Path(self.directory.name) / self.key / 'replicate_01.json')
        self.assertEqual(record['metrics']['f1'], 0)

    def test_schema_errors_retry_but_are_not_scored_zero(self):
        client = FakeClient([{}, self.answer])
        with patch.object(evaluator.time, 'sleep'):
            self.assess(client)
        record = evaluator.read(Path(self.directory.name) / self.key / 'replicate_01.json')
        self.assertEqual(record['accepted_attempt'], 2)
        self.assertFalse(record['attempts'][0]['valid'])
        self.assertEqual(record['metrics']['f1'], 1)

    def test_tampered_scores_rejected(self):
        client = FakeClient([self.answer]); self.assess(client)
        path = Path(self.directory.name) / self.key / 'replicate_01.json'
        value = evaluator.read(path); value['metrics']['f1'] = .5; evaluator.write(path, value)
        with self.assertRaises(AssertionError): self.assess(client)
        self.assertEqual(client.calls, 1)

    def test_profile_changes_cannot_reuse_old_cell(self):
        client = FakeClient([self.answer]); self.assess(client)
        self.protocol['profile_sha256'] = 'different-profile'
        with self.assertRaises(AssertionError): self.assess(client)

    def test_quote_normalization_preserves_labels_rejects_changed_words(self):
        answer = copy.deepcopy(self.answer)
        answer['expert_fact_coverage'][0]['fact'] = 'Search for \\"title\\"'
        answer['predicted_fact_accuracy'][0]['label'] = 'M'
        result = evaluator.parse_response(json.dumps(answer), ['Search for "title'])
        self.assertEqual(result['f1'], 0)
        with self.assertRaises(ValueError): evaluator.parse_response(json.dumps(answer), ['Search for "other'])

    def test_complete_json_with_gateway_flag_uses_unchanged_content(self):
        raw = {'choices': [{'finish_reason': 'content_filter',
               'message': {'content': json.dumps(self.answer), 'refusal': None}}]}
        result = evaluator.parse_completion(raw, self.item['gold_facts'])
        self.assertEqual(result['f1'], 1)
        self.assertEqual(result['evaluation_details'], self.answer)

    def test_truncated_or_refused_responses_never_repaired(self):
        raw = {'choices': [{'finish_reason': 'content_filter',
               'message': {'content': json.dumps(self.answer)[:-2], 'refusal': None}}]}
        with self.assertRaises(ValueError): evaluator.parse_completion(raw, self.item['gold_facts'])
        raw['choices'][0]['message'] = {'content': json.dumps(self.answer), 'refusal': 'Cannot evaluate'}
        with self.assertRaises(ValueError): evaluator.parse_completion(raw, self.item['gold_facts'])


if __name__ == '__main__': unittest.main()
