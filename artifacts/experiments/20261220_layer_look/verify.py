"""Independently recompute the fitted scores on a cross-game sample and reaggregate all reported pairs."""

import json, hashlib, numpy as np
from tape import ROOT, RUN, CK, SEEDS, torch, load
from tokens import Eye
from pool import Pool
from endpoint import Endpoint
from fit import proposals


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    out = {}
    state = {}
    picks = np.arange(0, 4579, 113)
    xx = torch.tensor(load("dev", "x")[picks]).float()
    kv = torch.tensor(load("dev", "kv")[picks])
    for mode in (
        "plain",
        "layer",
        "last",
        "intent",
        "control",
        "pool",
        "pool_last",
        "end_intent",
        "end_control",
    ):
        for seed in SEEDS:
            path = RUN / f"{mode}{seed}_head.pt"
            ck = torch.load(path, map_location="cpu", weights_only=True)
            cls = Endpoint if mode.startswith("end_") else Pool if mode.startswith("pool") else Eye
            model = cls(mode)
            model.load_state_dict(ck["model"])
            assert ck["seed"] == seed and ck["mode"] == mode
            p = proposals(mode.removeprefix("end_"), seed)[1]
            logits = model((xx - ck["mean"]) / ck["std"], kv, p[picks] if p is not None else None)
            ref = np.load(RUN / f"{mode}{seed}_scores.npz")["on"][picks]
            assert np.isfinite(ref).all()
            diff = float(np.abs(logits.numpy() - ref).max())
            assert diff < 0.00003, diff
            state[mode + str(seed)] = {"sha256": digest(path), "max_abs": diff}
    out.update(checkpoint=digest(CK), checked_scenes=len(picks), heads=state)
    checks = {}
    for name in ["gaze", "feedback", "pool_scores", "forward", "body", "calibration"]:
        info = json.loads((ROOT / f"{name}.json").read_text())
        with np.load(ROOT / f"{name}.npz") as d:
            cache = dict(d)
        errors = []
        for j, key in enumerate(cache["pairs"]):
            for metric, record in info[key].items():
                mask = cache[metric + "_mask"]
                assert int(mask.sum()) == record["n"] and len(set(cache["episode"][mask])) == record["games"]
                q = cache[metric][:, j].mean(dtype=float)
                v = record["delta"][0]
                errors.append(float(abs(q - v)))
                assert abs(v - record["left"] + record["right"]) < 1.0e-8
                assert abs(np.mean(record["fits"]) - v) < 1.0e-8
        assert max(errors) < 1e-6
        checks[name] = [len(errors), max(errors)]
    out["estimates"] = checks
    print(len(state), max(x["max_abs"] for x in state.values()), checks)
    (ROOT / "verified.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    verify()
