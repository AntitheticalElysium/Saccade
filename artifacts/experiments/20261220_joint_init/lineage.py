"""Inspect actual fitted tensors and schedules, including read-specific training and negative controls."""

import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
CK = ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
PLACE = ROOT.parent / "20261218_memory_in_belief/run/final_1800.pt"


def identify(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False, mmap=True)


def main():
    torch.set_num_threads(1)
    b = load(CK)
    assert b["fixation_controller"]["served_version"] == 3521
    orig = b["model"]
    starting = load(PLACE)["world_reader"]
    arms = {}
    prefix = np.array(json.loads((ROOT / "fit_copy.json").read_text())["order"])
    for name in ["copy", "independent", "absent"]:
        path = RUN / f"fit_{name}.pt"
        a = load(path)
        assert a["next"] == 9 and a["arm"] == name
        d = json.loads((ROOT / f"fit_{name}.json").read_text())
        assert d["updates"] == a["log"] and np.array_equal(prefix, d["order"])
        for key, group in (
            ("weights", a["weights"]),
            ("family", a["family"]),
            ("eye", a["eye"]),
            ("head", a["head"]),
        ):
            for k, x in group.items():
                assert torch.isfinite(x).all(), (key, k)
        keys = set(orig.keys())
        assert keys.issubset(a["weights"])
        diff = {}
        for k in sorted(keys):
            pref = ".".join(k.split(".")[:1])
            if k.startswith("denoiser.place.stores"):
                pref = "original_value_maps"
            elif k.startswith("denoiser.place"):
                pref = "place"
            match = diff.setdefault(pref, [0, 0])
            match[0] += int(not torch.equal(a["weights"][k], orig[k]))
            match[1] += 1
        diff["spatial_reader"] = [
            sum(not torch.equal(a["head"][k], v) for k, v in starting.items()),
            len(starting),
        ]
        for k in ("belief", "denoiser", "outcome", "tsp", "pixels", "spatial_reader"):
            assert diff[k][0] > 0, k
        assert diff["perception"][0] == 0 and diff["original_value_maps"][0] == 0
        assert sum(t.numel() for t in a["family"].values()) == 807424
        oe = sorted(set(int(float(v["step"])) for v in a["eopt"]["state"].values()))
        ow = [
            sorted(set(int(float(a["opt"]["state"][v]["step"])) for v in u["params"] if v in a["opt"]["state"]))
            for u in a["opt"]["param_groups"]
        ]
        looks = np.concatenate([np.load(RUN / f"{name}_{j}_looks.npy") for j in range(9)])
        ref = np.concatenate([np.load(RUN / f"copy_{j}_looks.npy") for j in range(9)])
        assert np.array_equal(ref[:8, :32], looks[:8, :32])
        arms[name] = {
            "tensors_changed_total": diff,
            "optimizer_steps": ow,
            "gaze_steps": oe,
            "fraction_training_looks_different_from_copy": float((looks != ref).any(2).mean()),
            "sha256": identify(path),
        }
        print(name, oe, ow, flush=True)
    out = {"base": identify(CK), "reader": identify(PLACE), "models": arms}
    (ROOT / "lineage.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
