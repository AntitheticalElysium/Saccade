"""Re-use the frozen 2,500-update readers and paired panels on a newly saved world."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D

from .temporal import RUN

ENV = "artifacts.experiments.20261207_ap1p4_2500"
READERS = importlib.import_module(ENV + ".readers")
REPLAY = importlib.import_module(ENV + ".replay")
STEERING = importlib.import_module(ENV + ".steering")
REF_RUN = REPLAY.RUN


def pair(label, checkpoint):
    REPLAY.RUN = RUN
    REPLAY.CPS[label] = checkpoint
    for mode in ("uniform", "eye20"):
        REPLAY.capture(label, mode)


def refit(label, checkpoint):
    READERS.HERE = RUN.parent
    READERS.refit(checkpoint, label)


def scores(label, checkpoint):
    REPLAY.RUN = RUN
    REPLAY.CPS[label] = checkpoint
    for mode in ("uniform", "eye20"):
        REPLAY.score(label, mode)
        before = json.loads((REF_RUN / "step2500" / (mode + ".json")).read_text())
        after = json.loads((RUN / label / (mode + ".json")).read_text())
        for i,(a,b) in enumerate(zip(before["rows"], after["rows"], strict=True)):
            assert all(a[k] == b[k] for k in ("episode", "prefix", "seed", "expected"))
            with np.load(REF_RUN / "step2500" / f"{mode}-{i}.npz") as x, np.load(RUN / label / f"{mode}-{i}.npz") as y:
                np.testing.assert_array_equal(x["keys"], y["keys"])
        print(mode, "starts / seeds / keys match", flush=True)


@torch.inference_mode()
def steering(label, checkpoint):
    p4 = STEERING.P4
    api = p4.PANEL
    panel = json.loads((api.HERE / "run/sealed_v4_dev.json").read_text())
    panel["trials"] = panel["trials"][:32]
    api.SHORT.warm_short = p4.warm_short
    test = [(label, checkpoint, RUN), ("step2500", REPLAY.CPS["step2500"], REF_RUN)]
    results, paired = {}, {}
    for name, ckpt, folder in test:
        from types import SimpleNamespace
        reader = SimpleNamespace(player=STEERING.Tracker(READERS.RefitReader(folder / name / "reader.pt")))
        model, cfg = REPLAY.V4.load(ckpt, REPLAY.CPU)
        eps = D.load_split(cfg)["dev"]
        draws, tracks = api.evaluate(panel, model, cfg, eps, reader)
        both = p4.both(panel, tracks)
        results[name] = dict(both=both.sum(1).tolist(), draws=draws,
                             factual=api.factual_floor(panel, model, eps, reader)["both_first_directions_correct"])
        print(name, results[name]["both"], results[name]["factual"], flush=True)
        paired[name] = both
    d = (paired[label].astype(float) - paired["step2500"]).mean(0)
    sample = np.random.default_rng(3007).integers(len(d), size=(12000, len(d)))
    results["paired_change"] = [float(d.mean()), *np.quantile(d[sample].mean(1), [.025, .975]).tolist()]
    (RUN / label / "steering.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("label")
    parser.add_argument("jobs", nargs="+", choices=("refit", "pair", "score", "steering"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    for j in args.jobs:
        {"refit": refit, "pair": pair, "score": scores, "steering": steering}[j](args.label, args.checkpoint)


if __name__ == "__main__":
    main()
