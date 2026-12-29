"""Swap only the interpretation of reported uncertainty at a question. The actual history stays fixed."""

from pathlib import Path
import numpy as np
import sys, time, json, gc
from unittest.mock import patch
from base29 import torch, TR, GPU, save, HERE, sha, RUN
import read29 as R
import evaluate29 as E
import core29 as C
import score29 as S
from risk_fit import N0, MU
from sharing29 import check

NAMES = ["full", "calibrated", "temperature", "file", "off", "weight"]


def variance(inc, params):
    a, b, p, c = params
    if p > 1.0e-5:
        v = ((inc.double().log() - MU) * p).exp()
    else:
        v = inc.double().log() - MU
    return v.cumsum(1), (a, b, p, c)


def retrieve(item, lane, t):
    summary, (a, b, p, c) = item
    age = (t[:, None] - 1 - torch.arange(summary.size(1), device=t.device)).clamp_min(1)
    m = (summary[lane, t - 1, None] - summary[lane]) / age
    u = m.clamp_min(1.0e-24).log() / p if p > 1.0e-5 else m
    y = a + b * u + MU + age.double().log() + c * (age.double().log() - N0)
    # Noneligible future cells can have arbitrary (finite) padding.
    return torch.nn.functional.pad((y.clamp(-55, 35).exp() + 0.0001).float(), (C.P, 0), value=1.0)


original = R.shifts


def shifts(field, trace, lane, t):
    if not isinstance(trace, tuple):
        return original(field, trace, lane, t)
    old, which = trace
    d, _ = original(field, old, lane, t)
    return d, retrieve(which, lane, t)


@torch.no_grad()
def run(config, agent, mode):
    if GPU:
        TR.pin_kernels()
    model, head, arm, ck = E.opened(config, agent)
    recipe = json.loads((HERE / config).read_text())
    fit = HERE / f"risk_fit_{agent}.json"
    decide = json.loads(fit.read_text())
    assert decide["source"] == sha(HERE / "risk_fit.py")
    assert ck == json.loads((HERE / f"risk_source_{agent}.json").read_text())["model"]
    label = recipe["label"]
    target = RUN / f"calibration-{label}-{agent}"
    target.mkdir(exist_ok=True)
    b = recipe["evaluation"]["batch"]
    reps = recipe["evaluation"]["draws"]
    line = E.cases("dev")
    sec = time.monotonic()
    keep = mode in ["poor", "good", "clean"]
    for step in range(0, len(line), b):
        check()
        rows = line[step : step + b]
        dst = target / f"{mode}-{step}.npz"
        sig = dict(
            source=sha(__file__),
            ck=ck,
            fit=sha(fit),
            evaluation=E.source(),
            mode=mode,
            ids=[list(p) for p in rows],
        )
        if dst.exists():
            with np.load(dst) as z:
                assert json.loads(str(z["signature"])) == sig
            continue
        data = C.block([(g, j, mode, 28439) for g, j in rows])
        times, surface, _ = map(np.stack, zip(*[E.panel(g, j) for g, j in rows]))
        seed = 22270 + rows[0][0] * 24 + rows[0][1]
        root = R.replay(model, head, arm, data, torch.tensor(times), seed=seed)
        h = root[2]
        opt = R.answers(head, arm, data, root, ("full", "off", "file", "weight"))
        for tag, code in (("calibrated", decide["choice"]), ("temperature", "temp")):
            xy = variance(h["noise"], decide["calibration"][code]["arguments"])
            opt[tag] = (h["field"], (h["prefix"], xy))
        with patch.object(R, "shifts", shifts):
            err = R.predict(model, arm, data, root, opt, repeat=reps, seed=seed + 1, chunk=24)
        val = torch.stack([err[k] for k in NAMES], 1).cpu().numpy()
        gap = []
        if keep:
            for i, (g, j) in enumerate(rows):
                ref = RUN / "evaluation-dev" / f"{label}-{agent}" / f"{mode}-{g}-{j}.npz"
                with np.load(ref) as f:
                    assert json.loads(str(f["header"]))["checkpoint"] == ck
                    assert np.array_equal(f["t"], times[i])
                    for k in ("full", "off", "file", "weight"):
                        gap.append(
                            float(
                                np.max(abs(f["screen"][list(f["table"]).index(k)] - val[i, NAMES.index(k)]))
                            )
                        )
            assert max(gap) < 1.0e-5, gap
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez(
                f,
                signature=json.dumps(sig),
                identity=gap,
                cells=surface,
                values=val,
                eyes=data[0]["fixation"][:, C.P :].cpu().numpy(),
            )
        dst.with_suffix(".partial").replace(dst)
        if step % 12 == 0:
            print(mode, rows, max(gap, default=0.0), time.monotonic() - sec, flush=True)
        del opt, root, data, h
        gc.collect()


def score(config, agent, mode):
    label = json.loads((HERE / config).read_text())["label"]
    target = RUN / f"calibration-{label}-{agent}"
    paths = []
    response = []
    surfaces = []
    arms = []
    ck = set()
    identity = []
    for i in range(0, 96, 2):
        with np.load(target / f"{mode}-{i}.npz") as x:
            sig = json.loads(str(x["signature"]))
            assert sig["source"] == sha(__file__)
            response.extend(x["values"])
            surfaces.extend(x["cells"])
            ck.add(sig["ck"])
            identity.extend(x["identity"])
            for b, pair in enumerate(sig["ids"]):
                g, j = pair
                paths.append((g, j))
                orig = RUN / "evaluation-dev" / f"{label}-parent" / f"{mode}-{g}-{j}.npz"
                if orig.exists():
                    with np.load(orig) as ref:
                        assert np.array_equal(ref["surface"], x["cells"][b]) and np.array_equal(
                            ref["eye"], x["eyes"][b]
                        )
                        arms.append(ref["screen"][list(ref["table"]).index("file")])
    assert paths == E.cases("dev") and len(ck) == 1
    results = dict(weights=ck.pop(), peak_gap=max(identity, default=0.0), labels=NAMES)
    data = dict(zip(NAMES, np.stack(response, 1).astype(float)))
    if len(arms) == 96:
        data["parent"] = np.stack(arms)
    mask = np.stack(surfaces)
    for name in ("return", "recent", "ordinary", "whole"):
        ok = (
            mask == 4
            if name == "return"
            else mask == 2
            if name == "recent"
            else np.ones_like(mask, dtype=bool)
        )

        def each(x):
            hits = x[:, 8:] if name == "ordinary" else x[:, :8]
            return np.stack([ok.sum((1, 2)), (ok * hits).sum((1, 2))], 1)

        out = results[name] = {
            k: S.result(each(data["calibrated"]), each(v)) for k, v in data.items() if k != "calibrated"
        }
        print(name, [(k, round(100 * v["relative"][0], 3)) for k, v in out.items()])
    save(f"calibration_{label}_{agent}_{mode}", results)


if __name__ == "__main__":
    for m in sys.argv[3].split(","):
        if len(sys.argv) < 5:
            run(sys.argv[1], sys.argv[2], m)
        score(sys.argv[1], sys.argv[2], m)
