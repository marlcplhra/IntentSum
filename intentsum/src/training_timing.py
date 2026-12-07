"""Exclusive wall-time phases, with resumable sessions and atomic JSON reports."""
from copy import deepcopy
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class TrainingTimer:
    def __init__(self):
        self.previous = []
        self.session = dict(session_id=uuid.uuid4().hex, started_at_utc=utc_now(),
                            status='running', seconds={})
        self.phase = 'preprocessing'
        self.tick = time.perf_counter()
        self.checkpoint_id = None
        self.checkpoint_step = 0
        self.history_complete = True
        self.recovery_note = None
        self.last_validation_timing = None
        self.pending_save_started = None

    def switch(self, phase):
        now = time.perf_counter()
        totals = self.session['seconds']
        totals[self.phase] = totals.get(self.phase, 0.) + now-self.tick
        self.tick, self.phase = now, phase

    def snapshot(self, status=None):
        self.switch(self.phase)
        if status:
            self.session['status'] = status
        self.session['updated_at_utc'] = utc_now()
        self.session['wall_seconds'] = sum(self.session['seconds'].values())
        sessions = deepcopy(self.previous + [self.session])
        totals = {}
        for session in sessions:
            for phase, seconds in session['seconds'].items():
                totals[phase] = totals.get(phase, 0.)+seconds
        return dict(schema_version=1, unit='seconds', timestamps='UTC',
                    cumulative_wall_seconds=sum(totals.values()), cumulative_seconds=totals,
                    current_session=sessions[-1], sessions=sessions,
                    excludes_inter_session_downtime=True,
                    history_complete=self.history_complete, recovery_note=self.recovery_note,
                    checkpoint_id=self.checkpoint_id, checkpoint_step=self.checkpoint_step,
                    last_validation_timing=self.last_validation_timing)

    def checkpoint_state(self, step):
        self.checkpoint_id, self.checkpoint_step = uuid.uuid4().hex, step
        self.pending_save_started = time.perf_counter()
        return self.snapshot()

    @contextmanager
    def recording(self, path):
        try:
            yield
        except BaseException:
            # Ctrl-C and ordinary exceptions can record work since the latest
            # checkpoint too. SIGKILL/power loss can only recover persisted time.
            if self.phase == 'checkpoint_save' and self.pending_save_started is not None:
                self.last_validation_timing = dict(
                    global_step=self.checkpoint_step,
                    save_seconds=time.perf_counter()-self.pending_save_started,
                    save_completed=False)
            try:
                self.write(path, status='interrupted')
            except Exception:
                pass  # Do not hide the original training or storage exception.
            raise

    def restore(self, checkpoint, report_path):
        saved = checkpoint.get('timing_state')
        report = None
        try:
            report = json.loads(Path(report_path).read_text())
        except (OSError, ValueError):
            pass
        # A tiny sidecar written AFTER the checkpoint captures that checkpoint's
        # own save duration, which cannot be embedded in the same serialization.
        if saved and report and report.get('checkpoint_id') == saved['checkpoint_id']:
            saved = report
        elif saved:
            self.recovery_note = 'Checkpoint timing recovered; interrupted final save/report time may be missing.'
        if saved:
            self.recovery_note = self.recovery_note or saved.get('recovery_note')
            self.previous = deepcopy(saved['sessions'])
            for session in self.previous:
                if session['status'] == 'running':
                    session['status'] = 'interrupted_or_resumed'
            self.history_complete = saved['history_complete'] and self.recovery_note is None
            self.checkpoint_id = saved['checkpoint_id']
            self.checkpoint_step = saved['checkpoint_step']
            self.last_validation_timing = saved.get('last_validation_timing')
        else:
            self.history_complete = False
            self.recovery_note = 'Legacy checkpoint has no complete timing history; totals cover newly recorded sessions only.'
        return self.last_validation_timing

    def write(self, path, status=None):
        value = self.snapshot(status)
        path = Path(path)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
        temporary.replace(path)
        return value
