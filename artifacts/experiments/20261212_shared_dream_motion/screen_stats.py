import json

import numpy as np

from .common import CAM, OUT


def counts(f):
    with np.load(f) as a:
        true = a["true"]
        alt = a["alternative"]
        d = {}
        dirs = CAM.DELTA
        for arm, target in [
            ("real", true),
            ("factual", true),
            ("alternate", alt),
            ("cue_only", alt),
            ("bank_only", alt),
        ]:
            for mode, take in [("move", target.any(1)), ("stay", ~target.any(1))]:
                confidence = a[arm + "_conf"][take]
                good = (dirs[a[arm + "_tok"][take]] == target[take]).all(1)
                d[f"{arm}_{mode}"] = [
                    int((good & confidence).sum()),
                    len(good),
                    int(confidence.sum()),
                    int(good.sum()),
                ]
        d["factual_mse"] = float(a["factual_mse"].mean())
        return d


def main():
    all_ = {}
    for path in sorted(OUT.glob("screen_*.npz")):
        all_[path.stem] = counts(path)
    out = {}
    for kind in ("none", "identity", "global", "remap", "innovation", "stationary", "rigid", "centered", "visual"):
        rows = [v for k, v in all_.items() if k.endswith("_" + kind)]
        if rows:
            out[kind] = {
                k: np.mean([v[k] for v in rows], 0).tolist()
                if isinstance(rows[0][k], list)
                else np.mean([v[k] for v in rows])
                for k in rows[0]
            }
    (OUT / "screen_summary.json").write_text(json.dumps(dict(per_checkpoint=all_, pooled=out), indent=2) + "\n")
    if len(all_) == 16:
        frac = lambda k, stat: out[k][stat][0] / out[k][stat][1]
        score = lambda k: min(frac(k, "alternate_move"), frac(k, "alternate_stay"))
        valid = [
            k
            for k in ("global", "remap")
            if all(frac(k, "factual_" + z) >= frac("none", "factual_" + z) - 0.03 for z in ("move", "stay"))
        ]
        choice = max(valid or ["global", "remap"], key=score)
        (OUT / "selected.json").write_text(
            json.dumps(
                dict(candidate=choice, qualifying=valid, criterion={k: score(k) for k in ("global", "remap")}),
                indent=2,
            )
            + "\n"
        )
        print(choice)


if __name__ == "__main__":
    main()
