"""What an update of canonical Saccade costs, on this card: AP1 at 64 and at 256 steps, then AW1. From fresh weights and empty memories, so the asking of a long world isn't in it (the last AP1's whole run says what that adds).

    python speed.py [aw1]"""
import json, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import torch
from saccade import train as TR

if __name__ == "__main__":
    n = 16 * 64
    with tempfile.TemporaryDirectory(dir=Path.home() / ".cache/saccade_runs/20261228_canonical") as tmp:
        tmp = Path(tmp)

        def go(name, updates, steps, **k):
            cfg = TR.load_cfg()
            cfg["p1"]["monitor"]["windows"] = 8
            cfg["p1"].update(k.pop("p1", {}))
            torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
            TR.p1(cfg, 1, tmp / name, updates=updates, steps=steps, n_episodes=40, log_every=4, **k)
            rows = [r for r in map(json.loads, (tmp / name / "log.jsonl").read_text().splitlines()) if "sec_per_update" in r]
            print(f"{name}: {rows[-1]['sec_per_update']:.2f} s per update of {steps} steps, peak {max(r['peak_gib'] for r in rows):.2f} GiB", flush=True)
        if "aw1" not in sys.argv:
            go("64", 24, 64, checkpoints=False)
            go("256", 8, 256, checkpoints=False)
        else:
            go("parent", None, 64, p1=dict(frames=2 * n, checkpoint_every_fraction=1.))
            go("aw1", 14, 64, p1=dict(frames=2 * n, checkpoint_every_fraction=1.), parent=tmp / "parent/latest.pt")
