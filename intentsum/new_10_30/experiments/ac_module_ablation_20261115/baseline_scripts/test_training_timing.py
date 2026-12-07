"""Timing accounting, checkpoint/sidecar recovery, and actual trainer reports."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import train_text_t5_only_ocr as trainer
import test_t5_training as fixtures
from training_timing import TrainingTimer


class TimingClockTests(unittest.TestCase):
    def test_exclusive_phases_resume_and_idle_time_exclusion(self):
        now = [0.]
        with tempfile.TemporaryDirectory() as directory, \
                patch('training_timing.time.perf_counter', side_effect=lambda:now[0]):
            path = Path(directory)/'training_timing.json'
            timer = TrainingTimer()
            now[0] = 10.; timer.switch('model_initialization')
            now[0] = 12.; timer.switch('training')
            now[0] = 17.; timer.switch('validation')
            now[0] = 20.; timer.switch('checkpoint_save')
            checkpoint = dict(timing_state=timer.checkpoint_state(100))
            now[0] = 24.
            timer.last_validation_timing = dict(global_step=100,save_seconds=4.)
            report = timer.write(path)
            self.assertEqual(report['cumulative_wall_seconds'],24.)
            self.assertEqual(report['cumulative_seconds'],dict(
                preprocessing=10.,model_initialization=2.,training=5.,validation=3.,checkpoint_save=4.))
            now[0] = 1024.
            resumed = TrainingTimer()
            now[0] = 1025.; resumed.switch('resume_loading')
            last = resumed.restore(checkpoint,path)
            now[0] = 1027.; report = resumed.write(path)
            self.assertEqual(last['save_seconds'],4.)
            self.assertEqual(report['cumulative_wall_seconds'],27.)
            self.assertEqual(report['current_session']['wall_seconds'],3.)
            self.assertEqual(len(report['sessions']),2)
            self.assertTrue(report['history_complete'])

    def test_stale_sidecar_is_rejected_and_legacy_history_is_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'training_timing.json'
            timer = TrainingTimer()
            checkpoint = dict(timing_state=timer.checkpoint_state(1))
            timer.checkpoint_state(2)
            timer.write(path)
            recovered = TrainingTimer()
            recovered.restore(checkpoint,path)
            self.assertEqual(recovered.checkpoint_step,1)
            self.assertFalse(recovered.history_complete)
            self.assertIn('interrupted',recovered.recovery_note)
            legacy = TrainingTimer()
            legacy.restore({},path)
            self.assertFalse(legacy.history_complete)
            self.assertIn('Legacy',legacy.recovery_note)


class TrainerTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.StepCheckpointTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        fixtures.StepCheckpointTests.tearDownClass()

    def test_reports_sum_all_epoch_checks_and_completed_skip_preserves_them(self):
        harness = fixtures.StepCheckpointTests()
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = harness.train(directory)
            report = json.loads((root/'training_timing.json').read_text())
            self.assertEqual(report['current_session']['status'],'completed')
            self.assertEqual(report['checkpoint_step'],6)
            for phase in ('preprocessing','model_initialization','tokenization','training',
                          'validation','checkpoint_save','reporting'):
                self.assertGreater(report['cumulative_seconds'][phase],0)
            self.assertAlmostEqual(report['cumulative_wall_seconds'],sum(report['cumulative_seconds'].values()))
            checks = list(csv.DictReader(io.StringIO((root/'validation_loss.csv').read_text())))
            epochs = list(csv.DictReader(io.StringIO((root/'training_loss.csv').read_text())))
            for row in epochs:
                parts = [v for v in checks if v['Epoch']==row['Epoch']]
                self.assertEqual(len(parts),2)
                self.assertAlmostEqual(float(row['Val_Seconds']),sum(float(v['Val_Seconds']) for v in parts))
                self.assertAlmostEqual(float(row['Save_Seconds']),sum(float(v['Save_Seconds']) for v in parts))
            self.assertTrue(all(float(v['Train_Interval_Seconds']) > 0 for v in checks))
            original = (root/'training_timing.json').read_bytes()
            harness.train(directory)
            self.assertEqual((root/'training_timing.json').read_bytes(),original)

    def test_mid_epoch_resume_uses_matching_sidecar_without_losing_save_time(self):
        harness = fixtures.StepCheckpointTests()
        write = trainer.TrainingTimer.write
        def interrupt(timer,path,status=None):
            value = write(timer,path,status)
            if value['checkpoint_step']==2:
                raise RuntimeError('interrupt after timing report')
            return value
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(trainer.TrainingTimer,'write',new=interrupt):
                with self.assertRaisesRegex(RuntimeError,'interrupt after timing'):
                    harness.train(directory)
            root = next(Path(directory).rglob('training_timing.json')).parent
            first = json.loads((root/'training_timing.json').read_text())
            first_save = first['last_validation_timing']['save_seconds']
            harness.train(directory,resume_from_checkpoint='auto')
            report = json.loads((root/'training_timing.json').read_text())
            self.assertEqual(len(report['sessions']),2)
            self.assertTrue(report['history_complete'])
            checks = list(csv.DictReader(io.StringIO((root/'validation_loss.csv').read_text())))
            self.assertEqual(float(checks[0]['Save_Seconds']),first_save)
            state = torch.load(root/'last_checkpoint.pt',weights_only=False)
            self.assertEqual(state['global_step'],6)


if __name__=='__main__':
    unittest.main()
