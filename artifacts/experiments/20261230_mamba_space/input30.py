"""Signal size, dimensionality and causal measurement changes before entry into the first active mixer."""

from base30 import D, C, F, torch, np, HERE, OLD, RUN, GPU, sha, save
import boundary29 as W
from score29 import ci, boots
import develop30 as A
import sys, json, gc


def load(label):
    if label.startswith("dose_") or label.startswith("pooled_"):
        path = RUN / f"scan_{label}.pt"
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        head = {
            k.split(".", 1)[1]: w
            for k, w in saved["weights"].items()
            if k.startswith("head.")
        }
        obj = F.Estimate("direct", 1.0)
        assert json.load(open(HERE / f"scan_train_{label}.json"))["receipt"] == sha(
            path
        )
    else:
        group, key = label.split("-")
        folder = D.RUN if group == "study" else RUN
        path = folder / label / "latest.pt"
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        assert saved["completed"] == (480 if group == "development" else 120)
        head = saved["head"]
        if group != "study":
            _, arm, spec = A.settings(group + ".json", key)
            if group == "frames":
                from interface30 import Framed

                obj = Framed(arm)
            else:
                obj = F.Estimate(arm.mode, arm.power)
        else:
            obj = F.Estimate("direct" if key == "direct" else "active", 1.0)
    obj.load_state_dict(head)
    return obj.eval(), sha(path)


def covariance(a):
    x = a.flatten(0, 2).double()
    energy = (x * x).mean()
    mean = x.mean(0)
    centered = x - mean
    c = centered.T @ centered / len(x)
    eigen = torch.linalg.eigvalsh(c).clamp_min(0)
    p = eigen / eigen.sum().clamp_min(1.0e-20)
    rank = (-p @ p.clamp_min(1.0e-20).log()).exp()
    return dict(
        rms=float(energy.sqrt()),
        mean_fraction=float(mean.square().mean() / energy),
        centered=float(centered.square().mean().sqrt()),
        rank=float(rank),
        largest_fraction=float(p[-1]),
        instrument_fraction=float(
            a.double().var(0, unbiased=False).mean() / centered.square().mean()
        ),
    )


def interval(t):
    y = t.double().numpy()
    assert len(y) == 96 and np.isfinite(y).all()
    return [float(y.mean()), *ci(boots(96) @ y / len(y))]


def sensors(net):
    full = []
    inputs = []
    means = []
    for mode in ("clean", "good", "poor"):
        z = C.load(20, mode, 28439)
        data = C.section(z, 0, 960)
        a, b, _, v = net.encode(data, 0)
        full.append(v)
        inputs.append(torch.cat([a.mean(2), b], -1))
        means.append(float(v.square().mean().sqrt()))
    return dict(
        source=covariance(torch.stack(inputs)),
        delivered=covariance(torch.stack(full)),
        rms_by_mode=means,
    )


def act(net, mode, scalar):
    impacts = []
    for (g, j), entry in W.evidence(mode).items():
        tape = C.load(g, mode, 28439)
        s = entry["t"]
        slot = entry["slot"]
        d = {k: v[j : j + 1, s : s + 1].clone() for k, v in tape.items()}
        delta = W.observed(entry, mode)["observations"]
        ordinary = net.encode(d, s)[-1]
        other = {k: t.repeat_interleave(5, 0) for k, t in d.items()}
        other["pairs"][1:, 0, slot, :84] = torch.as_tensor(delta)
        y = net.encode(other, s)[-1][:, 0]
        # The same row must reproduce the original even in a differently sized linear algebra call.
        assert (
            float((ordinary[0, 0] - y[0]).norm() / ordinary.norm().clamp_min(1.0e-8))
            < 1.0e-5
        )
        impacts.append(y)
    value = torch.stack(impacts)
    norm = lambda v: v.norm(dim=-1)
    unit = lambda v: v / norm(v).clamp_min(1.0e-12)[..., None]
    out = {}
    for what, (a, b) in zip(("normal", "along"), ((1, 2), (3, 4))):
        x, y = value[:, a], value[:, b]
        rms = (x - y).square().mean(1).sqrt()
        out[what] = dict(
            rms=interval(rms),
            direction=interval(norm(unit(x) - unit(y))),
            relative=interval(rms / scalar["rms"]),
            vs_centered=interval(rms / scalar["centered"]),
        )
    return out


@torch.no_grad()
def trial(name):
    net, stamp = load(name)
    features = sensors(net)
    y = features["delivered"]
    table = {m: act(net, m, y) for m in ("good", "poor")}
    print(
        name,
        "RMS,mean share,rank,first share,instrument share,wall effect/full & centered",
        np.round(
            [
                y[k]
                for k in (
                    "rms",
                    "mean_fraction",
                    "rank",
                    "largest_fraction",
                    "instrument_fraction",
                )
            ]
            + [table["good"]["normal"][k][0] for k in ("relative", "vs_centered")],
            4,
        ),
        flush=True,
    )
    save(
        "input_" + name,
        dict(signal=features, wall=table, model=stamp, code=sha(__file__)),
    )


if __name__ == "__main__":
    assert not GPU
    for name in sys.argv[1:]:
        trial(name)
        gc.collect()
