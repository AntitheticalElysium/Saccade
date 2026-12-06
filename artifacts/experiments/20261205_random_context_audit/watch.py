"""Read the existing transient service until its evaluator rows are complete or it fails."""

import json
import subprocess
import time
from zipfile import BadZipFile

from .read_turns import HERE, RUN, read


SERVICE = "saccade-pacman-persistent-scratch-1205.service"
ROWS = RUN / "held_persistent_half_rows.npz"
REPORT = RUN / "held_persistent_half.json"
RESULT = HERE / "persistent_turns.json"
CHECKPOINT = RUN / "persistent_scratch" / "ckpt_05.pt"
GATE_LOG = RUN / "persistent_scratch_gate.log"


def service():
    args = ["systemctl", "--user", "show", SERVICE, "-p", "ActiveState,SubState,Result,ExecMainStatus"]
    info = subprocess.run(args, check=True, text=True, capture_output=True).stdout
    return dict(line.split("=", 1) for line in info.splitlines() if "=" in line)


def event_data():
    if not (ROWS.is_file() and REPORT.is_file() and CHECKPOINT.is_file()):
        return None
    try:
        exported = json.loads(REPORT.read_text())
        current = read(ROWS)
    except (EOFError, BadZipFile, json.JSONDecodeError):
        return None
    assert current["sites"] == 47 and set(current["arms"]) == {"native", "scratch"}
    for arm, value in current["arms"].items():
        assert exported[arm]["n"] == current["sites"]
        assert [exported[arm]["hit"][i] for i in (0, 4, 9)] == value["hit_8px_at_game_updates_6_30_60"]
        value["factual_reader_hit"] = exported[arm].get("factual_hit")
    return current


def main():
    stage = None
    while True:
        rows = event_data()
        if rows is not None:
            saved = json.dumps(rows, indent=2) + "\n"
            RESULT.write_text(saved)
            print(saved, end="", flush=True)
            return
        state = service()
        if state.get("ActiveState") not in ("active", "activating"):
            tail = GATE_LOG if GATE_LOG.is_file() else RUN / "persistent_scratch_train.log"
            last = "\n".join(tail.read_text(errors="replace").splitlines()[-12:])
            raise SystemExit(f"Stopped without complete evaluator rows. {state}\n{last}")
        now = "evaluation" if GATE_LOG.is_file() else "training"
        if stage != now:
            print(f"Live observer sees {now}", flush=True)
            stage = now
        time.sleep(45)


if __name__ == "__main__":
    main()
