"""Matched representation samples. Queries use only earlier activations. The reference movement builds the judge."""

import sys, json, time
from pathlib import Path
from base29 import torch, TR, GPU, RUN, HERE, np, save, sha
import evaluate29 as E
import core29 as C
import curve29
import frame29 as F
from sharing29 import check

LABELS = (16, 64, 256)
SENSORS = ("clean", "good", "poor")
FIT = range(10, 20)
GROUPS = (*FIT, 20, 2, 3, 4, 5)


def indexed(group, slots, device):
    b = torch.arange(len(slots), device=device)
    t = torch.arange(256, 960, 16, device=device)
    q = t[None] + ((group * 24 + torch.as_tensor(slots, device=device)) % 16)[:, None]
    assert q.shape[1] == 44 and q.max() < 960
    return b[:, None], q


def center(field, pose, t):
    # Rotate the two correction axes with the observer, then move the calendar origin.
    local = C.B.rot(field.mT, -pose[..., None]).mT
    a, b = local.chunk(2, -1)
    arg = F.phases(t)[..., None, :]
    x, y = arg.cos(), arg.sin()
    return torch.cat([a * x + b * y, b * x - a * y], -1)


def targets(truth, pose, row, t, dt):
    s = t[:, :, None] - dt
    before = pose[row, t - 1, 2]
    raw = pose[row[:, :, None], s, :2] - pose[row, t, :2][:, :, None]
    exact = truth[row[:, :, None], s, :2] - truth[row, t, :2][:, :, None]
    y = C.B.rot(exact, (pose[row, t, 2] - truth[row, t, 2])[:, :, None]) - raw
    return C.B.rot(y, -before[:, :, None])


def panel(hist, pose, truth, group, slots):
    b, t = indexed(group, slots, pose.device)
    gather = lambda x: x[b, t - 1].float()
    dt = torch.as_tensor(LABELS, device=pose.device)
    ground = targets(truth, pose, b, t, dt)
    normal = lambda x: torch.nn.functional.layer_norm(x, (256,))
    cols = dict(
        h=normal(gather(hist["posterior"])),
        current=normal(gather(hist["post_fresh"])),
        no_past=normal(gather(hist["post_no_moments"])),
    )
    prior = hist["field"][b, t]
    local = center(prior, pose[b, t - 1, 2], t - 1)
    compare = C.B.clock(1 - dt) - C.B.clock(torch.ones_like(dt))
    from_view = compare @ local.mT
    calendar = C.B.clock(t[:, :, None] - dt) - C.B.clock(t[:, :, None])
    actual = C.B.rot(calendar @ prior.mT, -pose[b, t - 1, 2][:, :, None])
    diff = float((actual - from_view).abs().max())
    assert diff < 2.0e-5, diff
    out = dict(**cols, active=local.flatten(-2), target=ground, native=actual, t=t)
    assert torch.equal(hist["estimate"][b, t - 1], prior)
    return {k: x.detach().cpu().numpy() for k, x in out.items()}, diff


def synthetic():
    torch.manual_seed(28026)
    b, n = 3, 961
    state = torch.randn(b, n, 2, 24) * 0.17
    f = torch.randn(b, n, 256)
    hist = dict(
        field=state, estimate=state.roll(-1, 1), posterior=f, post_fresh=f * 2, post_no_moments=f + 2
    )
    p = torch.randn(b, n, 3)
    truth = torch.randn_like(p)
    x, err = panel(hist, p, truth, 11, [0, 4, 9])
    # The identity check must also hold under a different external reference.
    mat = torch.randn(3)
    v = p.clone()
    v[..., :2] = C.B.rot(v[..., :2], mat[2]) + mat[:2]
    v[..., 2] += mat[2]
    labels = dict(hist, field=C.B.rot(state.mT, mat[2]).mT)
    labels["estimate"] = labels["field"].roll(-1, 1)
    z, _ = panel(labels, v, truth, 11, [0, 4, 9])
    delta = {k: float(np.max(abs(z[k] - x[k]))) for k in z}
    assert max(delta.values()) < 0.00001, delta
    u = C.B.Update(torch.cat([state, state[:, -1:]], 1), torch.zeros(b, n), 0, None, None, None)
    _, measured, goal, _, _ = C.B.movement(u, p, truth)
    r, t = indexed(11, [0, 4, 9], p.device)
    old = t[:, :, None] - torch.tensor(LABELS)
    for name, vv in (("native", measured), ("target", goal)):
        v0 = vv[r[:, :, None], t[:, :, None], old]
        transformed = C.B.rot(v0, -p[r, t - 1, 2][:, :, None])
        delta["teacher_" + name] = float(np.max(np.abs(x[name] - transformed.numpy())))
        assert delta["teacher_" + name] < 1.0e-5
    clear, _ = panel(hist, p, p, 11, [0, 4, 9])
    assert np.max(abs(clear["target"])) == 0
    print(err, delta)
    save("evidence_probe_check", dict(source=sha(__file__), frame=err, gauge=delta))


@torch.no_grad()
def collect(config, agent):
    assert GPU
    TR.pin_kernels()
    model, head, arm, ck = E.opened(config, agent)
    name = Path(config).stem + "-" + agent
    base = RUN / "projections" / name
    base.mkdir(parents=True, exist_ok=True)
    tic = time.monotonic()
    for g in GROUPS:
        for mode in SENSORS:
            out = base / f"{g}-{mode}.npz"
            check()
            sig = json.dumps(
                dict(
                    group=g,
                    mode=mode,
                    model=ck,
                    script=sha(__file__),
                    labels=LABELS,
                    earlier=E.source(),
                    evidence=sha(HERE / "curve29.py"),
                    observed=sha(C.RECORDS / f"evidence-{g}-{mode}-28439.pt"),
                ),
                sort_keys=True,
            )
            if out.exists():
                with np.load(out) as f:
                    assert str(f["sig"]) == sig
                continue
            rows = []
            drift = 0.0
            for start in range(0, 24, 2):
                slots = [start, start + 1]
                check()
                data = C.block([(g, j, mode, 28439) for j in slots], total=960)
                hist = curve29.without_drawing(model, head, arm, data, ("fresh", "no_moments"))
                x, err = panel(hist, data[1]["pose"], data[2], g, slots)
                rows.append(x)
                drift = max(err, drift)
            bundle = {k: np.concatenate([p[k] for p in rows]) for k in rows[0]}
            assert all(np.isfinite(v).all() for v in bundle.values())
            with out.with_suffix(".part").open("wb") as f:
                np.savez(f, sig=sig, drift=drift, **bundle)
            out.with_suffix(".part").replace(out)
            print(agent, g, mode, drift, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        synthetic()
    else:
        collect(*sys.argv[1:])
