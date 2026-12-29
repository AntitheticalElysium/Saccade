"""Prequential relative geometry after a sensor repair. No change labels or dates sent to the model."""

import json
import time
import sys
from base29 import torch, np, sha, TR, save, RUN, GPU, HERE
import core29 as C
import read29 as R
import after29 as A
import evaluate29 as E
import curve29
import risk_transfer as RT
from score29 import result
from sharing29 import check

QUESTION = (8, 32, 64, 128, 256, 320)
DURATION = (5, 16, 64, 128, 256, 320)
FIELDS = ("error", "scale", "coverage", "NLL")


def measure(s, t, now, data, pat, calibration=None):
    x = data[1]["pose"]
    truth = data[2]
    row = torch.arange(len(x), device=x.device)[:, None, None]
    raw = x[row, s, :2] - x[row, t, :2]
    true = C.B.rot(truth[row, s, :2] - truth[row, t, :2], x[row, t, 2] - truth[row, t, 2])
    H, path = pat
    d = (H[row, t] @ (C.B.clock(s) - C.B.clock(t)).unsqueeze(-1)).squeeze(-1)
    v = (path[row, t - 1] - path[row, s]).clamp_min(0) + 0.0001
    if calibration is not None:
        q = RT.variance(now["noise"], calibration)
        var = RT.retrieve(q, row.expand_as(t).flatten(), t.flatten())
        v = var.gather(1, (s + C.P).flatten(0, 1)).unflatten(0, t.shape[:2])
    dist = (raw + d - true).square().sum(-1)
    data = torch.stack(
        (
            dist.sqrt(),
            v.sqrt(),
            (dist <= 4 * (np.sqrt(20) - 1) * v).float(),
            v.log() + 3 * torch.log1p(dist / (4 * v)),
        ),
        -1,
    )
    assert data.shape == (len(x), len(QUESTION), len(DURATION), len(FIELDS))
    assert data.isfinite().all()
    return data


@torch.no_grad()
def compute(model, head, arm, g, j, cal):
    spec = [(g, n, m, 28439) for n in (j, j + 1) for m in ("poor", "regain")]
    data = C.block(spec)
    h = curve29.without_drawing(model, head, arm, data)
    edge = torch.as_tensor([A.boundary(w, n) for w, n, _, _ in spec], device=C.DEV)
    valid = torch.arange(1001, device=edge.device)[None] <= edge[::2, None]
    same = {
        k: float((h[k][::2][valid].float() - h[k][1::2][valid].float()).abs().max())
        for k in ("posterior", "noise", "field", "estimate")
    }
    assert max(same.values()) < 1.0e-5, same
    t = edge[:, None, None] + torch.as_tensor(QUESTION, device=C.DEV)[None, :, None]
    s = t - torch.as_tensor(DURATION, device=C.DEV)[None, None]
    assert s.min() >= 0 and t.max() < 1001
    args = (s, t, h, data)
    base = h["field"], h["prefix"]
    answers = dict(
        real=measure(*args, base), raw=measure(*args, (torch.zeros_like(h["field"]), h["prefix"]))
    )
    if arm.mode == "active":
        silent = R.recovered(head, arm, data, h, "deny")
        answers["deny"] = measure(*args, silent)
    if cal is not None:
        answers["calibrated"] = measure(*args, base, cal)
        assert torch.equal(answers["calibrated"][..., 0], answers["real"][..., 0])
    # Heading after the boundary is in the old global frame. It cancels over a post-only interval.
    mask = s[1::2] >= edge[1::2, None, None]
    gap = float(answers["raw"][1::2, ..., 0][mask].max())
    assert gap < 0.0001, gap
    return same, gap, {k: v.unflatten(0, (2, 2)).cpu().numpy() for k, v in answers.items()}


def run(config, agent):
    if GPU:
        TR.pin_kernels()
    model, head, arm, digest = E.opened(config, agent)
    tag = Pathname(config)
    cal = None
    code = None
    if agent == "joint" and tag == "study":
        assert json.loads((HERE / "risk_source_joint.json").read_text())["model"] == digest
        doc = json.loads((HERE / "risk_fit_joint.json").read_text())
        cal = doc["calibration"][doc["choice"]]["arguments"]
        code = sha(HERE / "risk_fit_joint.json")
    src = json.loads((HERE / "shared_paths.json").read_text())
    out = RUN / f"change-{tag}-{agent}"
    out.mkdir(exist_ok=True)
    sig = json.dumps(
        dict(
            checkpoint=digest,
            sources={
                name: sha(HERE / name)
                for name in (
                    "change29.py",
                    "after29.py",
                    "curve29.py",
                    "shared_paths.json",
                    "risk_transfer.py",
                )
            },
            fit=code,
            replay=E.source(),
        ),
        sort_keys=True,
    )
    stamp = time.monotonic()
    for g in range(136, 140):
        for mode, path in src["cases"][str(g)]["digests"].items():
            assert sha(C.RECORDS / f"evidence-{g}-{mode}-28439.pt") == path
        for j in range(0, 24, 2):
            check()
            dest = out / f"{g}-{j}.npz"
            if dest.exists():
                with np.load(dest) as prev:
                    assert str(prev["sig"]) == sig
                continue
            same, gap, y = compute(model, head, arm, g, j, cal)
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    sig=sig,
                    fwd=max(same.values()),
                    raw=gap,
                    g=g,
                    j=j,
                    **{"x_" + k: v for k, v in y.items()},
                )
        print(tag, agent, g, round(time.monotonic() - stamp, 1), flush=True)


def interval(x):
    avg = x.mean(0)
    n = len(x)
    rng = np.random.default_rng(56012)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=12000) / n
    sample = (weights @ x.reshape(n, -1)).reshape(-1, *x.shape[1:])
    return np.stack([avg, *np.quantile(sample, [0.025, 0.975], axis=0)], axis=-1)


def Pathname(config):
    return config.rsplit(".", 1)[0]


def read(config, agent):
    tables = []
    versions = set()
    path = RUN / f"change-{Pathname(config)}-{agent}"
    fwd = 0
    raw = 0
    for g in range(136, 140):
        for j in range(0, 24, 2):
            with np.load(path / f"{g}-{j}.npz") as q:
                versions.add(str(q["sig"]))
                assert g == int(q["g"]) and j == int(q["j"])
                tables.append({k[2:]: q[k] for k in q.files if k.startswith("x_")})
                raw = max(raw, float(q["raw"]))
                fwd = max(fwd, float(q["fwd"]))
    assert len(versions) == 1
    source = versions.pop()
    assert json.loads(source)["sources"]["change29.py"] == sha(__file__)
    return dict(source=json.loads(source), raw=raw, forward=fwd), {
        k: np.concatenate([z[k] for z in tables]).astype(float) for k in tables[0]
    }


def score(config, agent):
    meta, values = read(config, agent)
    if (
        agent == "joint"
        and Pathname(config) == "study"
        and (RUN / "change-study-local/139-22.npz").exists()
    ):
        other, local = read(config, "local")
        meta["control"] = other
        assert np.array_equal(values["raw"][..., 0], local["raw"][..., 0])
        values["local"] = local["real"]
    meta.update(walks=96, labels=FIELDS, query=QUESTION, lag=DURATION)
    for key, x in values.items():
        assert x.shape == (96, 2, 6, 6, 4)
        if key == "raw":
            # No scale forecast from raw odometry. Report the movement only.
            x = x[..., :1]
        q = x[:, 1]
        base = values["real"][:, 1, ..., : q.shape[-1]]
        meta[key] = dict(
            poor=interval(x[:, 0]),
            regain=interval(q),
            change=interval(q - x[:, 0]),
            vs_full_regain=interval(q - base),
        )
        print(
            key,
            [
                (QUESTION[t], DURATION[s], q[:, t, s].mean(0).round(4))
                for t, s in [(3, 2), (3, 4), (4, 4)]
            ],
        )
    save(f"change_{Pathname(config)}_{agent}", meta)


if __name__ == "__main__":
    if sys.argv[1] != "score":
        run(*sys.argv[1:])
    else:
        score(*sys.argv[2:])
