"""Offline checks of effective judge parameters and model compatibility."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import bifact_evaluator as backend
import evaluate_text_bifact_ocr_only as evaluator


class SamplingTests(unittest.TestCase):
    def setUp(self):
        environment = dict(os.environ)
        for key in ("BIFACT_TEMPERATURE", "BIFACT_REASONING_EFFORT", "BIFACT_SEED"):
            environment.pop(key, None)
        self.env = patch.dict(os.environ, environment, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        model = patch.object(backend, "MODEL_NAME", "gpt-4o-2024-11-20")
        model.start()
        self.addCleanup(model.stop)

    def test_both_stages_send_zero_temperature_and_preserve_json_mode(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Test output"))])
        with patch.object(backend, "get_client", return_value=client):
            backend.call_llm("First stage")
            backend.call_llm("Second stage", expect_json=True)
        calls = client.chat.completions.create.call_args_list
        for call in calls:
            self.assertEqual(call.kwargs["temperature"], 0.0)
            self.assertEqual(call.kwargs["model"], "gpt-4o-2024-11-20")
            self.assertNotIn("seed", call.kwargs)
        self.assertNotIn("response_format", calls[0].kwargs)
        self.assertEqual(calls[1].kwargs["response_format"], {"type": "json_object"})

    def test_explicit_temperature_and_optional_seed_are_recorded(self):
        with patch.dict(os.environ, {"BIFACT_TEMPERATURE": "0.1", "BIFACT_SEED": "42"}):
            expected = {"model": "gpt-4o-2024-11-20", "temperature": 0.1, "seed": 42}
            self.assertEqual(backend.request_parameters(), expected)
            self.assertEqual(evaluator.evaluator_metadata()["evaluator_request_parameters"], expected)

    def test_sol_omits_temperature_and_sets_supported_effort(self):
        with patch.object(backend, "MODEL_NAME", "gpt-6.1-sol"):
            self.assertEqual(backend.request_parameters(),
                             {"model": "gpt-6.1-sol", "reasoning_effort": "medium"})
            with patch.dict(os.environ, {"BIFACT_REASONING_EFFORT": "high"}):
                self.assertEqual(backend.request_parameters()["reasoning_effort"], "high")
            with patch.dict(os.environ, {"BIFACT_TEMPERATURE": "0"}):
                with self.assertRaisesRegex(ValueError, "does not support temperature"):
                    backend.request_parameters()

    def test_invalid_values_fail_before_client_creation(self):
        for temperature in ("-1", "3", "nan", "inf", "bad"):
            with self.subTest(temperature=temperature), \
                    patch.dict(os.environ, {"BIFACT_TEMPERATURE": temperature}), \
                    patch.object(backend, "get_client") as client:
                with self.assertRaises(RuntimeError):
                    backend.call_llm("Must not send")
                client.assert_not_called()
        with patch.object(backend, "MODEL_NAME", "gpt-6.1-sol"):
            for effort in ("none", "minimal", "invalid"):
                with self.subTest(effort=effort), patch.dict(os.environ, {"BIFACT_REASONING_EFFORT": effort}):
                    with self.assertRaises(ValueError):
                        backend.request_parameters()

    def test_temperature_can_be_omitted_for_compatible_endpoints(self):
        with patch.dict(os.environ, {"BIFACT_TEMPERATURE": "omit"}):
            self.assertNotIn("temperature", backend.request_parameters())


if __name__ == "__main__":
    unittest.main()
