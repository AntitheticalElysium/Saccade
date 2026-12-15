"""Manual evaluation-only recovery; completed stages persist, training never runs."""
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

from . import evaluation as E

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def file_sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unit_exit():
    """ExecStopPost also runs after a kernel kill, when Python finally cannot."""
    result = os.environ.get('SERVICE_RESULT', 'unknown')
    if result == 'success':
        return
    for path in (HERE/'STATUS.json', HERE/'readings/STATUS.json'):
        state = json.loads(path.read_text())
        if state.get('phase') == 'complete':
            continue
        state.update(phase='failed', failed_phase='evaluation', failed_at=now(),
                     error=f'systemd service result: {result}; exit {os.environ.get("EXIT_STATUS", "unknown")}')
        if 'current' in state:
            state['steps'][state['current']]['phase'] = 'failed'
        E.save(path, state)


def main():
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    with open(HERE/'.evaluation_resume.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        E.validate_sources(HERE)
        path = HERE/'STATUS.json'
        state = json.loads(path.read_text())
        assert state['phase'] in ('evaluation', 'failed'), state['phase']
        ckpt = Path(state['selection']['checkpoint_path'])
        assert file_sha(ckpt) == state['selection']['checkpoint_sha256']
        audit = Path(tempfile.mkdtemp(prefix='evaluation_resume_', dir=HERE))
        for src, name in ((path, 'root_STATUS.json'), (HERE/'readings/STATUS.json', 'queue_STATUS.json')):
            if src.exists():
                shutil.copy2(src, audit/name)
        state.setdefault('evaluation_recovery_history', []).append(dict(
            resumed_at=now(), cause='second global host OOM, 13:31 AEDT',
            previous_status=str(audit), evaluation_source_pins_sha256=file_sha(HERE/'SOURCE_PINS.json'),
            execution='serial; lightweight supervisor; keep completed stages',
            checkpoint_unchanged=True, training_restarted=False))
        state.update(phase='evaluation')
        state.pop('error', None)
        E.save(path, state)
        try:
            E.main(ckpt, resume=True)
            E.validate_sources(HERE)
            state.update(phase='complete', evaluation_completed_at=now())
        except BaseException as e:
            state.update(phase='failed', failed_phase='evaluation', failed_at=now(), error=repr(e))
            raise
        finally:
            E.save(path, state)


if __name__ == '__main__':
    unit_exit() if '--unit-exit' in sys.argv else main()
