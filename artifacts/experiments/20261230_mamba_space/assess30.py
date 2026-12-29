"""Keep the exact frozen physical and visual judges. New models, no validation-driven stopping."""

import sys, json
from pathlib import Path
from unittest.mock import patch
from base30 import D, TR, C, E, torch, np, RUN, HERE, OLD, sha, save, check
import develop30 as A
import score29 as S
import physical29 as J
import curve29 as Q
from factor29 import average_ci

MODES = ("poor", "good", "clean")
ASK = [
    "full",
    "weight",
    "file",
    "off",
    "deny",
    "now",
    "no_chunks",
    "no_moments",
    "fresh",
    "other_chunks",
    "other",
]
PANELS = range(2, 6)


def roots(config, key, step=None):
    doc, arm, _ = A.settings(config, key)
    return doc, arm, None


def run(config, key, step=None, names=None):
    qs = ASK if names is None else names
    with (
        patch.object(E, "opened", A.model),
        patch.object(E, "roots", roots),
        patch.object(E, "RUN", RUN),
    ):
        for mode in MODES:
            E.work(config, key, mode, qs, batch=2, reps=4, step=step)


@torch.no_grad()
def history(config, key):
    # Estimate the time course on the fixed development part of TRAIN. No final checkpoint selection.
    TR.pin_kernels()
    doc, arm, spec = A.settings(config, key)
    out = {}
    for n in [*doc["keep"], spec["groups"]]:
        step = n if n != spec["groups"] else None
        net, head, arm, digest = A.model(config, key, step)
        rows = out[n] = dict(checkpoint=digest, frames=n * 5760)
        for mode in MODES:
            samples = []
            scales = []
            for j in range(0, 24, 4):
                check()
                data = C.block(
                    [(20, k, mode, 28439) for k in range(j, j + 4)], total=960
                )
                h = Q.without_drawing(net, head, arm, data)
                metrics = E.gauges(data, h, dict(full=(h["field"], h["prefix"])))
                samples.append(metrics.cpu().numpy())
                x = h["see"].flatten(0, 2).float()
                cov = torch.cov(x.T)
                d = torch.linalg.eigvalsh(cov).clamp_min(0)
                p = d / d.sum().clamp_min(1.0e-12)
                scales.append(
                    [
                        float(x.std(0).mean()),
                        float((-(p * p.clamp_min(1.0e-12).log()).sum()).exp()),
                        float(-h["forecast"][:, 1:].mean()),
                    ]
                )
            rows[mode] = dict(
                geometry=np.concatenate(samples).mean(0),
                features=np.mean(scales, axis=0),
            )
        del net, head
        print(
            key,
            n,
            [r["geometry"][:, 5, 0].round(3) for r in (rows[m] for m in MODES)],
            flush=True,
        )
    save("learning_" + doc["label"] + "-" + key, out)


def calc(label):
    with (
        patch.object(S, "RUN", RUN),
        patch.object(S, "HERE", HERE),
        patch.object(S, "write", save),
        patch.object(
            S, "selection_times", lambda g, m: C.load(g, m, 28439)["selected"].numpy()
        ),
    ):
        S.report("dev", [label], MODES)


def get(name, mode):
    root, where = (
        (OLD, D.RUN) if name.startswith(("study-", "repeat-")) else (HERE, RUN)
    )
    key = f"dev-{name}-{mode}"
    with np.load(where / (key + ".npz")) as f:
        tab = dict(f)
    h = json.loads((root / (key + ".json")).read_text())["header"]
    assert h["source"]["draws"] == 4 and h["source"]["batch"] == 2
    return h, tab


def compare(name, against):
    result = {}
    for mode in MODES:
        h, a = get(name, mode)
        row = result[mode] = dict(
            trajectory=h["trajectory"], checkpoint=h["source"]["checkpoint"]
        )
        geo = row["motion"] = {}
        for lag in (5, 16, 32, 64, 128, 256, 512, 768):
            lab = "error" + str(lag)
            geo[lag] = S.result(a["full:" + lab], a["raw:" + lab])
        row["image"] = {}
        for cond in (
            "weight",
            "off",
            "file",
            "deny",
            "now",
            "no_chunks",
            "no_moments",
            "other_chunks",
            "other",
            "fresh",
        ):
            if cond + ":return" in a:
                row["image"][cond] = {
                    lab: S.result(a["full:" + lab], a[cond + ":" + lab])
                    for lab in ("return", "recent", "ordinary")
                }
                if cond + ":hit" in a:
                    row["image"][cond]["placement"] = S.result(
                        a["full:hit"], a[cond + ":hit"]
                    )
                if cond + ":error256" in a:
                    row["image"][cond]["position"] = S.result(
                        a["full:error256"], a[cond + ":error256"]
                    )
        row["placement"] = S.result(a["full:hit"], a["file:hit"])
        row["forecast"] = average_ci(a["reward"])
        row["hidden"] = {
            k: S.result(a[k], a[k.replace("later", "gone")])
            for k in a
            if k.endswith(("full_later", "full_ray_later", "full_bearing_later"))
        }
        row["peer"] = {}
        for peer in against:
            peerid, b = get(peer, mode)
            assert h["trajectory"] == peerid["trajectory"]
            keys = [
                "full:hit",
                "full:error256",
                "full:error64",
                "full:error768",
                "full:within256",
                "reward",
                "all:full_later",
            ]
            if not any(x.startswith("development-") for x in (name, peer)):
                keys.extend(["default:return", "default:recent", "default:ordinary"])
            row["peer"][peer] = {k: S.result(a[k], b[k]) for k in keys if k in b}
        print(
            mode,
            name,
            "motion at 256",
            np.round(geo[256]["difference"], 4),
            "placement",
            np.round(row["placement"]["difference"], 4),
            "view vs hold",
            np.round(row["image"]["weight"]["return"]["relative"], 4),
        )
    save("effects_" + name, result)


if __name__ == "__main__":
    if sys.argv[1] == "read":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif sys.argv[1] == "history":
        history(*sys.argv[2:])
    elif sys.argv[1] == "grade":
        calc(sys.argv[2])
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3:])
