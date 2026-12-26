"""Full original batch sizes, all forecast terms, bootstrap and a stress-test eye activation.
Private clock only. Never read an old source of training fields or publish outside this folder.
"""

from base import TR, FAST, torch, HERE, configuration, provenance, install
import json, sys, tempfile, numpy as np
from pathlib import Path


def clock(length, n, tag):
    mode = FAST + ("+refresh" if tag == "refresh" else "")
    cfg = configuration(mode)
    cfg["shortcut"]["bootstrap_start"] = 0
    cfg["memory"]["asking"]["late"] = dict.fromkeys(cfg["memory"]["asking"]["late"], 0)
    cfg["fixation"]["predictive_eye"].update(
        label_after_frames=0, label_interval=1024 if length == 64 else 4096, bootstrap_sites=32, bootstrap_steps=24
    )
    original = TR.Controller.learn
    full = []

    def stress(self, observed):
        original(self, observed)
        full.append(self.labelled)
        if self.initialized and not self.served_version:
            self.published.load_state_dict(self.candidate.state_dict())
            self.served_version = self.version
            self.mixture.fill_(self.settings["learned_share"])

    TR.Controller.learn = stress
    provenance()
    torch.cuda.set_per_process_memory_fraction(0.868)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="apcost-") as d:
        with install(mode):
            TR.p1(cfg, 1, Path(d), updates=n, log_every=1, steps=length, checkpoints=False)
        rows = [json.loads(q) for q in (Path(d) / "log.jsonl").read_text().splitlines()]
    assert len(rows) == n and all(r["steps"] == length and "motor" not in r for r in rows)
    assert full[-1] == 16 * n, full
    r = dict(
        length=length,
        n=n,
        mode=mode,
        seconds=np.mean([x["sec_per_update"] for x in rows[4:]]),
        peak=max(x["peak_gib"] for x in rows),
        lessons=full,
        rows=rows,
    )
    print("warm", r["seconds"], r["peak"], flush=True)
    (HERE / f"price_{length}_{tag}.json").write_text(json.dumps(r, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    clock(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
