"""Independent recomputation of paired scores and confidence intervals. Requires only NumPy and this folder."""

import numpy as np
import json
from pathlib import Path

FILE = Path(__file__).resolve().parent


def data(name):
    return json.loads((FILE / (name + ".json")).read_text())


def validate():
    z = dict(np.load(FILE / "paired.npz", allow_pickle=False))
    results = {}

    def check(name, truth, eps, delta, mask=None):
        delta = np.array(delta, float)
        if mask is None:
            mask = np.ones_like(delta, dtype=bool)
        m, ids = np.unique(eps, return_inverse=True)

        def group(v):
            return np.bincount(ids, weights=v.reshape(len(eps), -1).sum(1))

        num = group(delta * mask)
        den = group(mask.astype(float))
        assert int(den.sum()) == truth["n"] and np.count_nonzero(den) == truth["episodes"]
        estimate = num.sum() / den.sum()
        np.testing.assert_allclose(estimate, truth["difference"], atol=1e-6)
        rng = np.random.default_rng(15121)
        idx = rng.integers(0, len(m), size=(2000, len(m)))
        ci = np.percentile(num[idx].sum(1) / den[idx].sum(1), [2.5, 97.5])
        np.testing.assert_allclose(ci, truth["ci95"], atol=1e-6)
        results[name] = dict(
            n=truth["n"], episodes=truth["episodes"], effect=float(estimate), bounds=ci.tolist()
        )

    assert len(set(z["split_train"]) & set(z["split_valid"])) == 0
    for tag in ("old", "5", "7", "p", "q"):
        val = z[tag + "_pay"]
        ep = z[tag + "_e"]
        assert val.shape == (3027, 8) and len(set(ep)) == 1009

        def selected(variant):
            idx = z[tag + "_" + variant]
            return val[np.arange(len(ep)), idx].mean(0)

        if tag in ("old", "5", "7"):
            x = data("options_old_" + tag)
            truth = x["trials"][x["selected"]]["all"]["value"]
            ab = x["ablate"][x["selected"]]
        else:
            x = data("free")["results"][tag]["store:forecast_detach"]
            truth = x["value"]
            ab = x["interventions"]
        check("options_" + tag, truth, ep, selected("memory_full") - selected("visible_full"))
        if tag in ("old", "5", "7"):
            check(
                "extra_control_" + tag,
                data("strong")[tag]["store:forecast_detach"]["versus_sight"],
                ep,
                selected("memory_full") - selected("matched_sight"),
            )
        for arm in ("screen", "empty", "swap"):
            check(tag + "_" + arm, ab[arm], ep, selected("memory_full") - selected("memory_" + arm))
        check(
            "factual_" + tag,
            data("natural")[tag]["store:forecast_detach"]["primary"],
            ep,
            selected("nat_store:forecast_detach") - selected("nat_sight:forecast_detach"),
        )
        for name in ("screen", "empty", "swap", "blank"):
            check(
                tag + "_removed_" + name,
                data("removal")[tag][name],
                ep,
                selected("nat_store:forecast_detach") - selected("nat_control_" + name),
            )
    for tag in ("q", "autoregressive", "scramble"):
        key = "seq_" + tag + "_"
        pay = z[key + "pay"]
        j = np.arange(len(pay))
        check(
            key + "gain",
            data("sequences")[tag]["gain"],
            z["q_e"],
            pay[j, z[key + "store"]].mean(0) - pay[j, z[key + "sight"]].mean(0),
        )

        if tag != "q":
            for label in ("sight_full", "store_screen", "store_empty"):
                check(
                    key + "natural_" + label,
                    data("correlation")[tag][label],
                    z["q_e"],
                    (pay[j, z[key + "natural_store_full"]] - pay[j, z[key + "natural_" + label]]).mean(0),
                )

    def c(k):
        return (z[k + "_draw"] == z["y"][:, None]).mean(1)

    ep = z["rows"][:, 0]
    for name, doc in zip(("latest", "recaller", "rolling"), ("placement", "reranked", "rolling")):
        table = data(doc)
        for split in ("changed", "stable"):
            if doc == "placement":
                entry = table["all" if split == "changed" else split]["latest"]["visible"]
            else:
                entry = (table.get("scores", table))[split]["native"]
            check(name + split, entry, ep, c(name) - c("native"), z[split])
    for k in ["clear", "archive_after_seen_change", "archive"]:

        def match(arm):
            return (z["gen_" + arm + "_draw"] == z["gen_y"][:, None]).mean(1)

        check(
            "additional_" + k,
            data("ordinary")[k],
            z["gen_rows"][:, 0],
            match("learned") - match("native"),
            z["gen_" + k],
        )
    x = z["real_pred"]
    check("repeats", data("binding_native")["all"]["edit"], z["real_rows"][:, 0], x[:, 1] - x[:, 2])
    x = z["predicted"]
    s = z["exposed"]
    truth = data("gpu_binding_choice")["store:forecast_detach"]
    check(
        "edited_prediction", truth["affected"], z["edited"][:, 0], ((x[:, 1] - x[:, 2]) * s).sum(1) / s.sum(1)
    )
    pay = z["hypothetical"]
    y = z["reward"]
    valid = pay.max(1) - np.where(y >= y.max(1, keepdims=True) - 1.0e-6, pay, -np.inf).max(1) > 0.2
    i = np.arange(len(y))
    check(
        "edited_choice",
        truth["choice"],
        z["edited"][:, 0],
        (pay[i, z["edits"][:, :, 1]] - pay[i, z["edits"][:, :, 2]]).mean(0),
        valid,
    )
    assert len(set(z["reset"])) == 320

    def grade(k):
        d = z[k + "_death"]
        use = np.c_[np.ones(len(d), dtype=bool), np.logical_not(np.maximum.accumulate(d, axis=1)[:, :-1])]
        return (z[k + "_reward"] * use * 0.997 ** np.arange(256)).sum(axis=1)

    for k in ("reference", "matched", "wrong", "empty"):
        check("live_" + k, data("autonomy")["live"][k]["total"], z["reset"], grade("memory") - grade(k))
    assert not set(z["initial_ep"]) & set(z["repeat_ep"])
    for cut in ("full", "initial", "repeat"):
        tbl = data("factorial")[cut]
        for a, b in [
            ("memory", "reference"),
            ("memory", "matched"),
            ("guided", "reference"),
            ("reference", "matched"),
            ("guided", "memory"),
        ]:
            check(
                cut + "_" + a + "_" + b,
                tbl[a + "_" + b]["total"],
                z[cut + "_ep"],
                z[cut + "_" + a + "_total"] - z[cut + "_" + b + "_total"],
            )
    np.testing.assert_array_equal(z["use_ep"], z["repeat_ep"])
    for name in ("guided", "reference"):
        check(
            "displace_" + name,
            data("use")[name]["total"],
            z["use_ep"],
            z["use_" + name + "_on"] - z["use_" + name + "_off"],
        )
    path = FILE / "verified.json"
    path.write_text(json.dumps(results, indent=1) + "\n")
    print(len(results), "paired comparisons verified")


if __name__ == "__main__":
    validate()
