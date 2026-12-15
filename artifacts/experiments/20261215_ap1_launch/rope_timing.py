import json, sys, tempfile, statistics
from pathlib import Path
from importlib import import_module
from saccade import train as TR
S = import_module("artifacts.experiments.20261210_ap1_canonical.smoke")
cfg = S.recipe()
cfg["denoiser"]["spatial_rope"] = int(sys.argv[1])
with tempfile.TemporaryDirectory(dir="/tmp/claude-1000/s/311812486044/scratchpad") as d:
    TR.p1(cfg, 1, Path(d), updates=8, steps=int(sys.argv[2]), checkpoints=False, log_every=1)
    rows = [json.loads(l) for l in (Path(d) / "log.jsonl").read_text().splitlines() if "sec_per_update" in l]
print(json.dumps({"spatial": int(sys.argv[1]), "steps": int(sys.argv[2]), "times": [round(r["sec_per_update"], 3) for r in rows],
                  "median_after_4": round(statistics.median([r["sec_per_update"] for r in rows[4:]]), 3)}))
