"""Frozen representation tests. Inputs discarded after each fit. All intervals resample complete mazes."""

import gc, sys, json, time, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from score29 import HERE, RUN, boots, ci, digest, write

assert not torch.cuda.is_available()
torch.set_num_threads(1)
SENSORS = ("clean", "good", "poor")
EPOCHS = 25
STARTS = (4507, 6104)
QUESTIONS = (16, 64, 256)
PENALTY = (1.0e-5, 0.01, 0.1, 1.0, 10.0)
SOURCE = RUN / "projections"


def fetch(arm, groups, features):
    rows = []
    models = set()
    worst = 0.0
    for g in groups:
        items = []
        for m in SENSORS:
            path = SOURCE / arm / f"{g}-{m}.npz"
            with np.load(path) as f:
                sig = json.loads(str(f["sig"]))
                assert sig["group"] == g and sig["mode"] == m
                assert sig["script"] == digest(HERE / "evidence29.py")
                assert tuple(sig["labels"]) == QUESTIONS
                models.add(sig["model"])
                worst = max(worst, float(f["drift"]))
                ask = np.arange(256, 960, 16)[None] + ((g * 24 + np.arange(24)) % 16)[:, None]
                assert np.array_equal(ask, f["t"])
                items.append({key: f[key].astype("float32") for key in features})
        rows.append({k: np.stack([v[k] for v in items], axis=1) for k in features})
    assert len(models) == 1 and worst < 2.0e-5
    return {k: np.concatenate([x[k] for x in rows]) for k in features}, models.pop(), worst


def targets(x):
    assert x.shape[1:] == (3, 44, 3, 2)
    mag = np.log(0.01 + np.linalg.norm(x, axis=-1))
    return np.concatenate([x.reshape(*x.shape[:3], 6), mag], axis=-1)


def study_data(key, features):
    data = []
    checks = set()
    worst = 0
    for part in ((range(10, 20)), [20], range(2, 6)):
        sample, ck, gap = fetch(key, part, [*features, "target", "native"])
        worst = max(worst, gap)
        checks.add(ck)
        sample["y"] = targets(sample.pop("target"))
        data.append(sample)
    assert len(checks) == 1
    return data, checks.pop(), worst


def standardize(arrays, key):
    x = [np.ascontiguousarray(v[key].reshape(-1, v[key].shape[-1]), dtype="float32") for v in arrays]
    mean = x[0].mean(0, dtype="float64").astype("float32")
    sd = np.maximum(x[0].std(0, dtype="float64"), 1.0e-6).astype("float32")
    return [torch.from_numpy((z - mean) / sd) for z in x], mean, sd


def linear(inputs, responses):
    x, v, t = [z.double() for z in inputs]
    y, valid, _ = [z.double() for z in responses]
    a = x.T @ x / len(x)
    b = x.T @ y / len(x)
    best = float("inf")
    log = []
    for lam in PENALTY:
        w = torch.linalg.solve(a + lam * torch.eye(len(a), dtype=x.dtype), b)
        now = float((v @ w - valid).square().mean())
        log.append([lam, float((x @ w - y).square().mean()), now])
        if now < best:
            best, choice, winner = now, lam, w
    return (t @ winner).float(), dict(penalty=choice, trace=log)


def nonlinear(inputs, responses, seed):
    x, v, t = inputs
    y, v_out, _ = responses
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, y.shape[1])
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    generator = torch.Generator().manual_seed(seed + 250)
    log = []
    best = np.inf
    for epoch in range(EPOCHS):
        for block in torch.randperm(len(x), generator=generator).split(256):
            loss = (net(x[block]) - y[block]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            now = float((net(v) - v_out).square().mean())
            log.append([epoch + 1, float((net(x) - y).square().mean()), now])
            if now < best:
                best, choice, winner = (
                    now,
                    epoch + 1,
                    {k: v.detach().clone() for k, v in net.state_dict().items()},
                )
    net.load_state_dict(winner)
    with torch.no_grad():
        return net(t), dict(epoch=choice, trace=log)


def displaced(y):
    swap = np.arange(len(y)) ^ 2
    assert (swap // 24 == np.arange(len(y)) // 24).all()
    return y[swap]


def result(a, b):
    assert len(a) == len(b) and a.ndim == b.ndim == 1
    v = a.astype(float) - b
    band = ci(boots(len(a)) @ v / len(a))
    return [v.mean(), *band]


def dist(x, y):
    return np.linalg.norm((x[..., :6] - y[..., :6]).reshape(*y.shape[:3], 3, 2), axis=-1).mean(
        2, dtype=float
    )


def magnitude(x, y):
    return np.square(x[..., 6:] - y[..., 6:]).mean(2, dtype=float)


def describe(y, pred, methods):
    errors = {k: dist(y, z) for k, z in pred.items()}
    sizes = {k: magnitude(y, z) for k, z in pred.items()}
    summary = {}
    # Numbers are reported per fit. The average of errors, if wanted, is formed per environment.
    for key, z in errors.items():
        report = summary[key] = {}
        for j, mode in enumerate(SENSORS):
            ref = errors["zero"][:, j]
            q = z[:, j]
            report[mode] = row = dict(
                err=q.mean(0),
                vs_reported=[result(a, b) for a, b in zip(q.T, ref.T)],
                size=sizes[key][:, j].mean(0),
            )
            if key in methods:
                kind = key.split("_")[0]
                wrong = dist(y, displaced(pred[key]))[:, j]
                row.update(
                    vs_displaced=result(q[:, 2], wrong[:, 2]),
                    vs_fresh=result(q[:, 2], errors[kind + "_current"][:, j, 2]),
                    vs_without_moments=result(q[:, 2], errors[kind + "_no_past"][:, j, 2]),
                )
        for start, tag in ((0, "all"), (1, "drift")):
            pick = lambda k: sizes[k][:, start:, 2].mean(1)
            report[tag] = dict(
                mse=pick(key).mean(),
                vs_mean=result(pick(key), pick("zero")),
                vs_sensor=result(pick(key), pick("instrument")),
            )
    return summary


def run(arm):
    src = ["h", "current", "no_past"]
    if arm in ("study-joint", "study-local", "study-direct"):
        src.append("active")
    tic = time.monotonic()
    data, ck, check = study_data(arm, src)
    code = digest(Path(__file__))
    y = data[-1]["y"]
    assert y.shape == (96, 3, 44, 9)
    row_mean = data[0]["y"][..., 6:].mean((0, 1, 2), dtype=float)
    mean_per_sensor = data[0]["y"][..., 6:].mean((0, 2), dtype=float)
    zero = np.zeros_like(y)
    zero[..., 6:] = row_mean
    indicator = zero.copy()
    indicator[..., 6:] = mean_per_sensor[:, None]
    native = zero.copy()
    native[..., :6] = data[-1]["native"].reshape(*y.shape[:3], 6)
    predictions = {"zero": zero, "instrument": indicator, "native": native}
    train, mu, std = standardize(data, "y")
    logs = {}
    for source in src:
        view, *_ = standardize(data, source)
        for method in ("ridge", *STARTS):
            name = f"{method}_{source}"
            values, log = linear(view, train) if method == "ridge" else nonlinear(view, train, method)
            z = (values.numpy() * std + mu).reshape(y.shape)
            assert np.isfinite(z).all()
            logs[name] = log
            predictions[name] = z
            print(
                arm, name, dist(y, z).mean(0)[:, 2].round(3), round(time.monotonic() - tic, 1), flush=True
            )
        gc.collect()
    name = "readable_" + arm
    path = RUN / (name + ".npz")
    np.savez(path, y=y, **predictions)
    report = describe(y, predictions, logs)
    # Neither of these two references estimates size. Do not report their size as a separate test.
    for k in ("all", "drift"):
        del report["native"][k]
    for mode in SENSORS:
        del report["native"][mode]["size"]
    write(
        name,
        dict(
            score=code,
            model=ck,
            source=digest(HERE / "evidence29.py"),
            frame_error=check,
            data=digest(path),
            summary=report,
            learning=logs,
        ),
    )


def unit():
    # Numerical tests have no access to a continuation or its responses.
    rng = np.random.default_rng(2815)
    h = rng.normal(size=(36, 48)).astype("float32") * 0.07
    data = []
    for n in (48, 24, 24):
        q = rng.normal(size=(n, 3, 44, 36)).astype("float32")
        targets_ = (q @ h[:, :6]).reshape(n, 3, 44, 3, 2)
        data.append(dict(y=targets(targets_), h=q))
    train, mu, std = standardize(data, "y")
    x, *_ = standardize(data, "h")
    net, trace = linear(x, train)
    y = data[-1]["y"]
    test = (net.numpy() * std + mu).reshape(y.shape)
    v = dist(test, y)
    wrong = dist(displaced(test), y)
    assert v.max() < 0.002 and wrong.mean() > 0.2
    assert np.array_equal(displaced(displaced(test)), test)
    net, trace2 = nonlinear(x, train, STARTS[0])
    q = dist((net.numpy() * std + mu).reshape(y.shape), y)
    assert q.mean() < 0.18 * wrong.mean()
    print(v.mean(), q.mean(), wrong.mean(), flush=True)
    write(
        "decoder_test",
        dict(source=digest(Path(__file__)), linear=v.mean(), mlp=q.mean(), swap=wrong.mean()),
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        unit()
    else:
        for requested in sys.argv[1:]:
            run(requested)
