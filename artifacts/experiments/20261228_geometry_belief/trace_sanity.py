"""Verify the decoder and crossed histories on the two DEV intervention fixtures."""

import json, numpy as np
import trace_score as S
import hint
from pathlib import Path
from hint_cases import ROOT


def read():
    raw = []
    for file in ("3-4", "5-4"):
        z = dict(np.load(S.DATA / f"answers/{file}.npz"))
        z["id"] = file
        raw.append(z)
    demo = S.score(raw)
    scores = {}
    for k in (5, 2):
        a, b, labels, group = hint.inputs(k, "mat")
        take = np.zeros(len(a), bool)
        for v in raw:
            take |= group == 24 * v["group"] + v["j"]
        eyes = np.stack([a[take], b[take]]).astype(float)
        shown = np.concatenate([z[f"s{k}_mat"] for z in raw], axis=1)
        trained = np.load(S.DATA / "ridge.npz")
        maximum = 0.0
        for i, frame in enumerate(("body", "initial")):
            projection = eyes @ trained[f"mat{k}_{frame}"]
            peak = float(abs(projection - shown[:, :, i]).max())
            maximum = max(peak, maximum)
            assert peak < 1.0e-9
            margin = ((projection[0] - projection[1]) * labels[frame][take]).sum(-1)
            check = demo["scores"][f"s{k}_mat"][frame]["effect"]["events"]
            assert abs(check - margin.mean()) < 1.0e-9
        scores[k] = maximum
    return dict(rows=demo["questions"], decoder=scores, crossed=demo["longest_replay_gap"])


if __name__ == "__main__":
    verify = read()
    print(verify)
    (ROOT / "trace_sanity.json").write_text(json.dumps(verify, indent=1) + "\n")
