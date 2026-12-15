"""Read-only comparison of Claude's completed preflight checkpoints, including optimizer/history/RNG."""
import dataclasses
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def compare(a, b):
    out = {"tensor_leaves": 0, "other_leaves": 0, "differences": []}
    def visit(x, y, p):
        if isinstance(x, torch.Tensor):
            out["tensor_leaves"] += 1
            if not isinstance(y, torch.Tensor) or x.shape != y.shape or x.dtype != y.dtype or not torch.equal(x, y):
                d = {"path": p}
                if isinstance(y, torch.Tensor) and x.shape == y.shape and x.is_floating_point():
                    d["max_abs"] = float((x - y).abs().max())
                out["differences"].append(d)
        elif dataclasses.is_dataclass(x):
            for f in dataclasses.fields(x): visit(getattr(x, f.name), getattr(y, f.name), p + "." + f.name)
        elif isinstance(x, dict):
            if x.keys() != y.keys(): out["differences"].append({"path": p, "keys_differ": True})
            for k in x.keys() & y.keys(): visit(x[k], y[k], p + "." + str(k))
        elif isinstance(x, (list, tuple)):
            if len(x) != len(y): out["differences"].append({"path": p, "lengths_differ": True})
            for i, (xx, yy) in enumerate(zip(x, y)): visit(xx, yy, p + "." + str(i))
        else:
            out["other_leaves"] += 1
            same = np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
            if not same: out["differences"].append({"path": p})
    keys = ("model", "opt", "carry", "cache", "state", "streams", "rng", "cfg", "world_seed")
    for k in keys: visit(a[k], b[k], k)
    out["all_equal"] = not out["differences"]
    return out


def main():
    torch.set_num_threads(2)
    root = Path(sys.argv[1])
    a = torch.load(root / "straight_a/ckpt_02.pt", weights_only=False, map_location="cpu", mmap=True)
    out = {"root": str(root), "scope": "completed state comparison, not a new training run"}
    for name in ("straight_b", "resumed"):
        b = torch.load(root / name / "ckpt_02.pt", weights_only=False, map_location="cpu", mmap=True)
        out[name] = compare(a, b)
        del b
    b = torch.load(root / "straight_b/ckpt_02.pt", weights_only=False, map_location="cpu", mmap=True)
    r = torch.load(root / "resumed/ckpt_02.pt", weights_only=False, map_location="cpu", mmap=True)
    out["straight_b_vs_resumed"] = compare(b, r)
    out["interpretation"] = "Report all differences; resume is compared with the repeated-run numerical baseline."
    (HERE / "state_checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    assert out["straight_b_vs_resumed"]["all_equal"]


if __name__ == "__main__": main()
