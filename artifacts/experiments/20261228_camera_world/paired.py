"""Compare coordinate and score effects over independent complete mazes."""

from pathlib import Path
import numpy as np
import json
from judge import TESTS, ROOT, eligible, records, addresses, rebase, ci, ratios, bootratio

HOME = Path(__file__).resolve().parent


def score():
    truth = records()["pose"].numpy()
    frame = rebase(truth, truth[:, :1])
    _, edge, m, t, src, cell, target = eligible()
    order = np.lexsort((cell, src, edge))
    latest = np.full(len(m), -1)
    latest[edge[order]] = order
    valid = latest >= 0

    def group(arr):
        return np.bincount(m, weights=arr * valid, minlength=24)

    denom = group(valid)
    table = {}

    def load(label, case):
        with np.load(ROOT / (label + "-" + case + ".npz")) as f:
            delta = np.linalg.norm(f["post"][:, 200:, :2] - frame[:, 200:, :2], axis=-1)
            vote = addresses.project(f["sources"][latest], f["prior"][m, t], target)
            v = dict(
                metric=delta.mean(1),
                g1=f["g1"][:, 1:].mean(1),
                cell=group(f["weighted"]),
                address=group(vote),
                angle=np.mean(
                    np.abs(np.angle(np.exp(1j * (f["post"][:, 200:, 2] - frame[:, 200:, 2])))), axis=1
                )
                * 180
                / np.pi,
            )
            if "factor" in f:
                for k, x in enumerate(["travel", "heading"]):
                    v[x] = np.log(f["factor"][:, 1:, k]).mean(1)
            return v

    learners = [
        a
        for a in (
            "pilot",
            "adapt",
            "adaptblind",
            "expected",
            "expectedblind",
            "expectedlow",
            "instrument",
            "instrumentblind",
            "lagged",
            "laggedblind",
            "laggedexchange",
            "laggedpast",
            "laggedinfo",
            "pilotscaled",
            "pilotjoint",
            "pilotunchanged",
            "pilotlong",
            "onlinelong",
            "pilotfixed",
            "pilotoffset",
            "online",
            "onlinefixed",
            "pilotrecal",
            "onlinerecal",
            "onlineinfo",
            "pilotscaledinfo",
        )
        if (ROOT / (a + "-intact.npz")).exists()
    ]
    data = {
        label: {k: load(label, k) for k in TESTS if (ROOT / (label + "-" + k + ".npz")).exists()}
        for label in learners
    }

    def pair(y, x):
        d = {"address": ratios(y["address"] - x["address"], denom)}
        for k in ("g1", "cell"):
            d[k] = [v - 1 for v in bootratio(y[k], x[k])]
        for k in ("metric", "angle"):
            d[k] = ci(y[k] - x[k])
        return d

    for tag, bank in data.items():
        block = table[tag] = {}
        for k in ("clean", "intact"):
            if k not in bank:
                continue
            x = bank[k]
            score_detail = block[k] = dict(versus_original=pair(x, data["pilot"][k]))
            if "travel" in x:
                for z in ["travel", "heading"]:
                    score_detail[z] = np.exp(ci(x[z])).tolist()
            if tag + "blind" in data and k in data[tag + "blind"]:
                score_detail["versus_neutral"] = pair(x, data[tag + "blind"][k])
            for ref in ("expected", "instrument", "laggedexchange"):
                if (
                    ref != tag
                    and ref in data
                    and k in data[ref]
                    and tag in ("expectedlow", "instrument", "lagged")
                ):
                    score_detail["versus_" + ref] = pair(x, data[ref][k])
            if tag in ("laggedinfo", "laggedpast"):
                score_detail["versus_lagged"] = pair(x, data["lagged"][k])
            if tag == "online" and "onlinefixed" in data and k in data["onlinefixed"]:
                score_detail["versus_constant"] = pair(x, data["onlinefixed"][k])
            if tag in ("online", "onlineinfo", "pilotscaledinfo"):
                ref = "pilotscaled" if tag == "pilotscaledinfo" else "lagged"
                score_detail["versus_comparison"] = pair(x, data[ref][k])
            if tag == "pilotjoint" and k in ("intact", "clean"):
                part = "clean_count" if k == "clean" else "count"
                score_detail["optical_only"] = pair(data[tag][part], data["pilotscaled"][part])
                score_detail["composed_address"] = ratios(x["address"], denom)
                score_detail["optical_address"] = ratios(data[tag][part]["address"], denom)
            if tag in ("pilotjoint", "pilotunchanged", "pilotlong", "onlinelong"):
                target = "online" if tag.startswith("online") else "pilotscaled"
                score_detail["versus_unmodified"] = pair(x, data[target][k])
                score_detail["raw_motion"] = pair(x, data[target]["clean_count" if k == "clean" else "count"])
            if tag in ("pilotrecal", "onlinerecal"):
                ref = "online" if tag == "onlinerecal" else "pilotscaled"
                score_detail["versus_distinct_or_recent"] = pair(x, data[ref][k])
                score_detail["raw_motion"] = pair(x, data[ref]["clean_count" if k == "clean" else "count"])
            if tag == "pilotscaled":
                for suffix in ("fixed", "offset"):
                    ref = "pilot" + suffix
                    if ref in data and k in data[ref]:
                        score_detail["versus_" + suffix] = pair(x, data[ref][k])
            if tag.endswith(("low", "fixed", "offset", "scaled")):
                ref = (
                    "expected" if tag.endswith("low") else ("online" if tag.startswith("online") else "pilot")
                )
                score_detail["count"] = pair(x, data[ref]["clean_count" if k == "clean" else "count"])
            for control, ref in [
                ("count", "count" if k == "intact" else "clean_count"),
                ("shifted", "wrong" if k == "intact" else "clean_wrong"),
            ]:
                if ref in bank:
                    score_detail[control] = pair(x, bank[ref])
            print(
                tag,
                k,
                {
                    name: np.round(v["address"], 4).tolist() if isinstance(v, dict) else round(float(v[0]), 3)
                    for name, v in score_detail.items()
                },
            )
    (HOME / "within.json").write_text(
        json.dumps(table, indent=1, allow_nan=False, default=lambda v: v.item()) + "\n"
    )


if __name__ == "__main__":
    score()
