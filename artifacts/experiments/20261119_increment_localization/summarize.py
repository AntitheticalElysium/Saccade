"""Paired, parent-episode bootstrap for the frozen action and record contrasts."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


def paired(values, rows):
    values = np.asarray(values)
    episodes = np.array([row["episode"] for row in rows])
    groups = [values[episodes == e] for e in np.unique(episodes)]
    totals = np.array([g.sum(axis=0) for g in groups])
    sizes = np.array([len(g) for g in groups])
    rng = np.random.default_rng(20261119)
    picks = rng.integers(len(groups), size=(10000, len(groups)))
    draws = totals[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return np.r_[values.mean(), np.quantile(draws, [.025, .975])].round(5).tolist()


def projection(rows, mode, stage):
    return np.array([row[mode][stage]["move"] for row in rows])


def main():
    result = {}
    for before_path in sorted(HERE.glob("f4_*_paired.json")):
        name = before_path.name
        if not (HERE / name.replace("f4_", "hud_")).is_file():
            continue
        before, after = read(name), read(name.replace("f4_", "hud_"))
        assert before["conditions"] == after["conditions"] == ["N/N", "D/N", "N/D", "D/D"]
        result[name] = {}
        for cohort, rows in before["rows"].items():
            other = after["rows"][cohort]
            assert [(r["episode"], r["t"]) for r in rows] == [(r["episode"], r["t"]) for r in other]
            result[name][cohort] = {}
            for stage in rows[0]["native"]:
                a, b = (projection(r, "native", stage) for r in (rows, other))
                contrast = {"native_action": (3, 0), "direct_action_at_noop_belief": (1, 0),
                            "belief_action_at_noop_query": (2, 0), "direct_action_at_do_belief": (3, 2)}
                result[name][cohort][stage] = {
                    "f4_mean_digit_map": a.mean(0).round(5).tolist(),
                    "hud_mean_digit_map": b.mean(0).round(5).tolist(),
                    "hud_minus_f4_action_effect": {label: {feature: paired(
                        (b[:, i, cell] - b[:, j, cell]) - (a[:, i, cell] - a[:, j, cell]), rows)
                        for cell, feature in enumerate(("digit", "map"))} for label, (i, j) in contrast.items()},
                }

    path = HERE / "p15_10_paired.json"
    if path.is_file():
        d = read(path.name)
        assert d["conditions"] == ["N/N", "D/D"]
        result["p15"] = {}
        for cohort, rows in d["rows"].items():
            result["p15"][cohort] = {}
            for stage in rows[0]["native"]:
                a = projection(rows, "native", stage)
                entry = {}
                for mode in ("native", "direct_off", "via_mamba_off", "both_off", "sham_both_off"):
                    b = projection(rows, mode, stage)
                    entry[mode] = {"mean_digit_map": b.mean(0).round(5).tolist()}
                    if mode != "native":
                        entry[mode]["digit_change"] = {"noop": paired(b[:, 0, 0] - a[:, 0, 0], rows),
                                                       "do": paired(b[:, 1, 0] - a[:, 1, 0], rows),
                                                       "contrast": paired((b[:, 1, 0] - b[:, 0, 0]) -
                                                                          (a[:, 1, 0] - a[:, 0, 0]), rows)}
                result["p15"][cohort][stage] = entry

    for key, file in (("exact", "EXACT_DIGITS.json"), ("centered", "CENTERED_DIGITS.json")):
        if not (HERE / file).is_file():
            continue
        d = read(file)
        result[key] = {}
        for cohort in sorted({r["item"] for r in d["rows"]}):
            rows = [r for r in d["rows"] if r["item"] == cohort]
            old = int(cohort[-1])
            result[key][cohort] = {}
            for mode in ("native", "half", "off", "sham"):
                vals = np.array([r[mode] for r in rows])
                base = np.array([r["native"] for r in rows])
                result[key][cohort][mode] = {
                    "digit_hist_noop_do": [np.bincount(vals[:, i].flatten(), minlength=10).tolist() for i in range(2)],
                    "delta_true_do": paired((vals[:, 1] == old + 1).mean(1) - (base[:, 1] == old + 1).mean(1), rows),
                    "delta_false_noop": paired((vals[:, 0] != old).mean(1) - (base[:, 0] != old).mean(1), rows),
                    "delta_action_contrast": paired(((vals[:, 1] == old + 1).mean(1) - (vals[:, 0] == old + 1).mean(1)) -
                                                     ((base[:, 1] == old + 1).mean(1) - (base[:, 0] == old + 1).mean(1)), rows),
                }
                if f"{mode}_map" in rows[0]:
                    result[key][cohort][mode]["mean_map_noop_do"] = np.asarray(
                        [r[f"{mode}_map"] for r in rows]).mean(axis=(0, 2)).round(5).tolist()
    (HERE / "SUMMARY.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
