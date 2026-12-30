"""Distinguish three simulated sensor regimes from adaptation to a change.
Use only the final two new checkpoints, prior trajectories, frozen clocks and no new training."""

from base30 import C, D, E, TR, HERE, RUN, OLD, torch, np, sha, save, check, GPU
import json, sys, time, gc
from unittest.mock import patch
import develop30 as A
import after29 as J
import change29 as Z
import physical29 as V
import curve29 as Q
import read29 as R
from score29 import boots, ci
import orders30

MODES = ("clean", "good", "poor", "gain", "yaw")
WORLDS = ("development-young", "development-youngjoint")
SOURCES = ("normal", "other", "fresh", "no_moments", "deny")
LAG = np.arange(256, 961, 64)


def interval(v):
    assert v.shape == (96,) and np.isfinite(v).all()
    return np.asarray([float(v.mean()), *ci(boots(96) @ v / 96)])


def order(a, b):
    return interval(((a > b) + 0.5 * (a == b)).mean(1))


def metrics(g, j, pose, field, rate):
    p = pose.astype(float)
    y = V.raw(g)[0][j]
    t = LAG
    s = t - 256
    delta = np.einsum("ncd,nd->nc", field[t].astype(float), V.dates[s] - V.dates[t])
    d = V.turn(p[t, 2] - y[t, 2], y[s, :2] - y[t, :2]) - (p[s, :2] - p[t, :2])
    e = V.norm(delta - d)
    v = rate.astype(float).cumsum()
    v = (v[t - 1] - v[s]).clip(0) + 0.0001
    return dict(
        raw=V.norm(d),
        error=e,
        scale=v**0.5,
        emission=rate[t - 1].astype(float),
        coverage=e**2 <= 4 * v * (np.sqrt(20) - 1),
        score=np.log(v) + 3 * np.log1p(e**2 / (4 * v)),
    )


def combine(parts):
    return {k: np.stack([p[k] for p in parts]) for k in parts[0]}


def from_file(label, m, pin):
    records = []
    for g, j in E.cases("dev"):
        with np.load(RUN / "evaluation-dev" / label / f"{m}-{g}-{j}.npz") as f:
            assert json.loads(str(f["header"]))["checkpoint"] == pin
            records.append(metrics(g, j, f["pose"], f["field_full"], f["risk"]))
    return combine(records)


@torch.no_grad()
def transfer(model, h, arm, mode, control=None):
    worst = 0.0
    cases = E.cases("dev")
    z = []
    for i in range(0, len(cases) if control is None else 2, 2):
        check()
        pair = cases[i : i + 2]
        data = C.block([(g, j, mode, 28439) for g, j in pair])
        a = Q.without_drawing(model, h, arm, data)
        for n, (g, j) in enumerate(pair):
            z.append(
                metrics(
                    g,
                    j,
                    data[1]["pose"][n].cpu().numpy(),
                    a["field"][n].cpu().numpy(),
                    a["noise"][n].cpu().numpy(),
                )
            )
    y = combine(z)
    if control is not None:
        worst = max(
            float(abs(q.astype(float) - control[k][:2]).max()) for k, q in y.items()
        )
        assert worst < 1.0e-5, worst
    return y, worst


def extract(head, arm, pack, moments, source):
    if source == "normal":
        return moments["noise"], moments["prefix"]
    rows = []
    fn = head.predict

    def read(*args, **kw):
        answer = fn(*args, **kw)
        rows.append(answer.risk)
        return answer

    with patch.object(head, "predict", read):
        _, p = R.recovered(head, arm, pack, moments, source)
    x = torch.cat(rows, 1)
    assert torch.equal(x.cumsum(1), p)
    return x, p


def switch(model, h, arm):
    table = []
    ticks = torch.as_tensor(Z.QUESTION, device=C.DEV)
    durations = torch.as_tensor(Z.DURATION, device=C.DEV)
    gaps = []
    for g in range(136, 140):
        for j in range(24):
            check()
            data = C.block([(g, j, m, 28439) for m in ("poor", "regain")])
            edge = J.boundary(g, j)
            m = Q.without_drawing(model, h, arm, data, ("fresh", "no_moments"))
            prefix = max(
                float(
                    (m[k][0, : edge + 1].float() - m[k][1, : edge + 1].float())
                    .abs()
                    .max()
                )
                for k in ("field", "noise", "posterior", "estimate")
            )
            t = (edge + ticks)[None, :, None].expand(2, -1, -1)
            s = t - durations[None, None, :]
            assert s.min() >= 0 and t.max() < 1001
            record = {}
            for source in SOURCES:
                em, path = extract(h, arm, data, m, source)
                record[source] = (
                    Z.measure(s, t, m, data, (m["field"], path)).cpu().numpy()
                )
                samples = (edge + ticks)[:, None] + torch.arange(-7, 1, device=C.DEV)
                record[source + "_rate"] = (
                    em[:, samples].double().log().mean(-1).cpu().numpy()
                )
                if source == "other" and arm.mode == "direct":
                    assert torch.equal(em, m["noise"].flip(0))
            raw = Z.measure(s, t, m, data, (torch.zeros_like(m["field"]), m["prefix"]))
            record["raw"] = raw.cpu().numpy()
            gap = float(raw[1, ..., 0][s[1] >= edge].max())
            assert gap < 0.0001 and prefix < 1.0e-5
            gaps.append((gap, prefix))
            table.append(record)
        print(arm.name, "switch", g, np.round(np.max(gaps, 0), 7), flush=True)
    return combine(table), np.max(gaps, 0)


def grade(known, shift):
    datasets = {}
    for m, d in known.items():
        row = datasets[m] = {k: interval(v.mean(1)) for k, v in d.items()}
        row["scale_above_clean"] = order(d["scale"], known["clean"]["scale"])
        row["scale_above_mild"] = order(d["scale"], known["good"]["scale"])
        row["single_above_clean"] = order(d["emission"], known["clean"]["emission"])
    actual = shift["normal"]
    active = {}
    for a, delay in enumerate(Z.QUESTION):
        r = active[delay] = dict(observation_rate={})
        for what in SOURCES:
            rates = shift[what + "_rate"][:, :, a]
            r["observation_rate"][what] = np.exp(interval(rates[:, 1] - rates[:, 0]))
        durations = {}
        for b, dt in enumerate(Z.DURATION):
            z = durations[dt] = {}
            for k, label in enumerate(Z.FIELDS):
                d = actual[:, :, a, b, k]
                z[label] = dict(
                    recovered=interval(d[:, 1]),
                    continued=interval(d[:, 0]),
                    difference=interval(d[:, 1] - d[:, 0]),
                )
                for source in SOURCES[1:]:
                    # Same signed position in all probability comparisons.
                    vs = shift[source][:, 1, a, b, k]
                    if k == 0:
                        assert np.array_equal(d[:, 1], vs)
                    else:
                        z[label][source] = interval(d[:, 1] - vs)
            z["raw"] = interval(shift["raw"][:, 1, a, b, 0])
        r["duration"] = durations
    return datasets, active


@torch.no_grad()
def run(label):
    assert GPU
    TR.pin_kernels()
    family, k = label.split("-")
    model, h, arm, pin = A.model(family + ".json", k)
    tic = time.monotonic()
    known = {m: from_file(label, m, pin) for m in MODES[:3]}
    gap = max(transfer(model, h, arm, m, known[m])[1] for m in MODES[:3])
    assert np.allclose(
        order(known["poor"]["scale"], known["good"]["scale"]),
        json.loads((HERE / "size_diagnostic.json").read_text())["measurements"][label][
            "results"
        ]["path"]["order"]["severe_above_mild"],
    )
    print(k, "verified", gap, flush=True)
    for m in MODES[3:]:
        known[m] = transfer(model, h, arm, m)[0]
        print(k, m, round(time.monotonic() - tic, 1), flush=True)
    shift, gaps = switch(model, h, arm)
    calibrated, switched = grade(known, shift)
    path = RUN / f"reliability_{label}.npz"
    np.savez_compressed(
        path,
        **shift,
        **{m + "_" + f: v for m, z in known.items() for f, v in z.items()},
    )
    save(
        "reliability_" + label,
        dict(
            known=calibrated,
            switched=switched,
            model=pin,
            script=sha(__file__),
            evaluator=sha(Z.__file__),
            data=sha(path),
            prefix_checks=gaps,
            baseline=gap,
        ),
    )
    print(k, "done", round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        assert arg in WORLDS
        run(arg)
        gc.collect()
