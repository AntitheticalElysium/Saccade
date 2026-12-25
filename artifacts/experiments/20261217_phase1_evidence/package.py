"""Small sufficient statistics from frozen causal experiments. Does not invoke any model."""

from .common import np, ROOT, npz, K, name, info
from .draw import MAIN, STABLE
import csv


def run():
    table = {}
    for suffix, arms in [("", MAIN), ("_stable", STABLE)]:
        d = npz("raw" + suffix)
        out = {k: v for k, v in d.items() if v.ndim == 1 or k == "location"}
        for k in arms:
            for field in [
                "hard",
                "early",
                "hit",
                "old",
                "truth_prob",
                "mse",
                "logp",
                "first",
                "first_prob",
                "first_mse",
                "other",
                "same",
            ]:
                u = d[k + "_" + field]
                out[k + "_" + field] = (
                    u.astype("i1")
                    if field in ("hard", "early")
                    else u.astype(float).mean(1)
                    if u.ndim == 2
                    else u
                )
        for k, v in out.items():
            table["stable_" + k if suffix else "changed_" + k] = v
        if not suffix:
            fields = [
                "second",
                "episode",
                "i",
                "t",
                "slot",
                "boundary",
                "last",
                "delay",
                "before",
                "distinct",
                "dark",
                "n",
                "n_A",
                "n_B",
                "covered",
                "n_unclassified",
                "mismatch",
                "A_mass",
                "B_mass",
                "old_total",
                "self_gain",
                "other_abs",
            ]
            names = [
                "old",
                "truth",
                "probe_actual",
                "probe_last_sensor",
                "probe_original",
                "probe_replay",
                "probe_same",
            ]
            metrics = [
                k + "_" + f
                for k in [
                    "F",
                    "A",
                    "B",
                    "AB",
                    "table",
                    "table_AB",
                    "clear",
                    "latest_pose",
                    "latest",
                    "stale",
                    "neutral",
                    "whole_empty",
                ]
                for f in ("hit", "old", "mse")
            ]
            with (ROOT / "cells.csv").open("w", newline="") as stream:
                w = csv.writer(stream, lineterminator="\n")
                w.writerow(fields + names + metrics)
                for j in np.argsort(out["j"]):
                    w.writerow(
                        [out[k][j] for k in fields]
                        + [name(out[k][j]) for k in names]
                        + [out[k][j] for k in metrics]
                    )
    np.savez_compressed(ROOT / "paired.npz", **table)
    columns = [
        "site",
        "stable",
        "source_time",
        "source_cell",
        "alpha",
        "old_only",
        "mixed",
        "writes",
        "earlier_clear",
        "updated_clear",
        "pre_fraction",
        "leverage",
        "off_pose_abs",
        "aligned",
    ]
    v = np.concatenate([npz(f"weights_{g:02d}")["rows"] for g in np.unique(npz("panel")["rows"][:, 5])])
    np.savez_compressed(ROOT / "donors.npz", **{k: v[:, i] for i, k in enumerate(columns)})
    info("saved", len(table), len(v), K)


if __name__ == "__main__":
    run()
