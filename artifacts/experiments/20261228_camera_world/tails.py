"""By-walk error checks and tail risk. These are descriptive, not formal new acceptance tests."""

from pathlib import Path
import json
from contextlib import nullcontext
import numpy as np
from cross import J, extra

HOME = Path(__file__).parent


def compare(label, base):
    original = J.records()["pose"].numpy()
    actual = J.rebase(original, original[:, :1])
    result = {}
    for tag, raw in [("clean", "clean_count"), ("intact", "count")]:
        with (
            np.load(J.ROOT / (label + "-" + tag + ".npz")) as obs,
            np.load(J.ROOT / (base + "-" + raw + ".npz")) as count,
        ):
            y = obs["post"]
            speed = obs["factor"][:, 64::64, 0] if "factor" in obs else np.ones((len(y), 1))
            x = count["post"]
        a, b = [np.linalg.norm(q[..., :2] - actual[..., :2], axis=-1) for q in (x, y)]
        ref, corrected = [d[:, 200:].mean(1) for d in (a, b)]
        finite = np.max(b, 1)
        case = int(np.argmax(finite))
        instant = int(np.argmax(b[case]))
        direct = np.argmax(speed)
        witness = J.panel[J.INDEX[case]].astype(int)
        result[tag] = dict(
            n=J.N,
            change=J.ci(corrected - ref),
            mae=J.ci(corrected),
            distribution=np.quantile(corrected, [0.0, 0.5, 0.9, 0.95, 1.0]).tolist(),
            absolute=np.quantile(b[:, 200:], [0.5, 0.9, 0.95, 0.99, 0.999, 1.0]).tolist(),
            excursions=[int(np.sum(finite > q)) for q in (0.5, 1.0, 2.0, 4.0)],
            improved=int(np.sum(corrected < ref)),
            worse_by_quarter=int(np.sum(corrected - ref > 0.25)),
            worst=dict(
                panel=case,
                episode=witness.tolist(),
                step=instant,
                drift=float(finite[case]),
                reference=float(a[case, instant]),
            ),
            active_gain_extremes=int((speed > 5).sum()),
            largest=float(speed.max()),
            sum=int(speed.size),
            most_surprising_walk=int(np.unravel_index(direct, speed.shape)[0]),
        )
    print(
        label,
        "improved in drift",
        result["intact"]["improved"],
        "clean maxima >.5,1,2,4",
        result["clean"]["excursions"],
        "max",
        result["clean"]["worst"],
    )
    return result


def run():
    table = {}
    for extended in (False, True):
        with extra() if extended else nullcontext():
            suffix = "72" if extended else ""
            main = "pilotcue72" if extended else "pilotscaled"
            for label in (
                (main, main),
                ("pilotjoint" + suffix, main),
                ("pilotslope" + suffix, main),
                ("later" + suffix, "later" + suffix),
                ("lagged" + suffix, "lagged" + suffix),
                ("laggedinfo" + suffix, "lagged" + suffix),
                ("pilotlong" + suffix, main),
            ):
                key, control = label
                if not all(
                    (J.ROOT / (u + "-" + q + ".npz")).exists()
                    for u, q in [
                        (key, "clean"),
                        (key, "intact"),
                        (control, "clean_count"),
                        (control, "count"),
                    ]
                ):
                    continue
                table[key] = compare(*label)
    (HOME / "tails.json").write_text(json.dumps(table, indent=1, allow_nan=False, default=float) + "\n")


if __name__ == "__main__":
    run()
