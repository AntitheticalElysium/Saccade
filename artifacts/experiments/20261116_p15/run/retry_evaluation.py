"""Retry evaluation on the existing selected P1.5 checkpoint."""
import importlib
import json
import subprocess
import sys
from pathlib import Path

worker = importlib.import_module("artifacts.experiments.20261104_p1f21.run")
here = Path(__file__).resolve().parents[1]
status = here / "STATUS.json"
state = json.loads(status.read_text())
assert state.get("training_completed_at"), "Training completion is required"
assert state.get("phase") == "failed" and state.get("failed_phase") == "evaluation", state.get("phase")
checkpoint = Path(state["selection"]["checkpoint_path"])
assert worker.TR.file_sha256(checkpoint) == state["selection"]["checkpoint_sha256"]
worker.validate_sources(here)
state.setdefault("previous_evaluation_failures", []).append(
    {key: state.pop(key) for key in ("evaluation_started_at", "failed_phase", "failed_at", "error")}
)
state.update(phase="evaluation", evaluation_started_at=worker.now(), evaluation_unit="saccade-p15-eval")
worker.write(status, state)
try:
    subprocess.run([sys.executable, "-u", "-m", "artifacts.experiments.20261116_p15.evaluation", str(checkpoint)],
                   cwd=worker.TR.ROOT, check=True)
    worker.validate_sources(here)
except BaseException as error:
    state.update(phase="failed", failed_phase="evaluation", failed_at=worker.now(), error=repr(error))
    worker.write(status, state)
    raise
state.update(phase="complete", evaluation_completed_at=worker.now())
worker.write(status, state)
