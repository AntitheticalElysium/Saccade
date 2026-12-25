"""Controlled stream replay from v3521. No writes to the trained agent/controller."""

from copy import deepcopy
import sys
from .base import C, A, parts, OUT, output, np, save, torch, write
from .align import center, rms

MODES = (
    "fixed",
    "fixed4",
    "new4",
    "new",
    "labels",
    "features",
    "none",
    "scale",
    "rescale",
    "preserve",
    "smooth",
    "rolling",
)
SEEDS = (13519, 50213, 91283)


def tensor(x):
    return torch.as_tensor(x).float()


def xy(d):
    return (tensor(d["x"]), tensor(d["y"]))


def anchors(ctrl):
    a = np.load(OUT / "anchor.npz")
    small = xy(a)
    relabel = xy(parts("dense6_", 38))
    early = tuple(t.float() for t in ctrl["anchor"])
    loc = a["loc"]
    row = torch.arange(len(loc))[:, None]
    fresh_small = tuple(u[row, loc] for u in relabel)
    # Use the same unordered sets for pooling in both full-width arms.
    return {
        "fixed": early,
        "fixed4": small,
        "new": relabel,
        "new4": fresh_small,
        "features": (fresh_small[0], small[1]),
        "labels": (small[0], fresh_small[1]),
    }


def distribution(head, x):
    return (head(x).sum(-1) / 0.125).softmax(-1)


def train(ctrl, data, buffer, X, Y, seed, tag):
    net = C.GR.LookHead(512)
    net.load_state_dict(ctrl["candidate"])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0002, weight_decay=0.05)
    opt.load_state_dict(deepcopy(ctrl["optimizer"]))
    nm = ctrl["mean"]
    sd = ctrl["std"]
    original = ctrl["scale"]

    def norm(x):
        return (x - nm) / sd

    original_scale = original.clone()
    replay = buffer.get(
        tag, buffer["fixed"] if tag in ("scale", "relative", "scalar", "slow") else buffer["new"]
    )
    nx, ny = norm(replay[0]), center(replay[1])
    dense = rms(center(buffer["new"][1]))
    # Loss normalization alone leaves the score interpreted under original units at inference.
    # In the output-adjusted arm the head is in refreshed units. First preserve the unnormalized predictor.
    scale = dense if tag in ("scale", "rescale", "preserve") else original
    if tag == "relative":
        scale = dense / (dense / original).log().mean().exp()
    if tag == "scalar":
        scale = original * (dense / original).log().mean().exp()
    if tag == "slow":
        for g in opt.param_groups:
            g["lr"] *= 0.25
    factor = original / scale
    if tag == "preserve":
        layer = net.head[-1]
        with torch.no_grad():
            before = net(X[:8]) * original
            layer.weight.mul_(factor[:, None])
            layer.bias.mul_(factor)
            torch.testing.assert_close(before, net(X[:8]) * scale, rtol=0.0001, atol=0.000001)
        # Reinitialize just the changed layer's moments, so this arm is exploratory.
        for par in layer.parameters():
            opt.state.pop(par, None)
    gen = torch.Generator().manual_seed(seed)
    trajectory = []
    stats = []
    rolling = tuple(u.clone() for u in buffer["new4"])
    offset = 0
    ema = deepcopy(net)

    def loss(x, y, i):
        pred = center(net(x[i]))
        # preserve the canonical policy parameterization in the loss-only normalization stress test
        if tag in ("scale", "rescale", "relative", "scalar"):
            return (((pred * original - y[i]) / scale) ** 2).mean()
        return ((pred - y[i] / scale) ** 2).mean()

    def record(k, metrics):
        with torch.no_grad():
            model = ema if tag == "smooth" else net
            p = distribution(model, X)
            g = ((p - 1 / 49) * Y).sum(1)
            trajectory.append(p.half().numpy())
            stats.append(
                dict(
                    index=k,
                    visual=float(g.mean()),
                    peak=float(p.max(1).values.mean()),
                    drift=float((p - distribution(Candidate, X)).abs().sum(1).mean() / 2),
                    **metrics,
                )
            )

    Candidate = deepcopy(net)
    Candidate.load_state_dict(ctrl["candidate"])
    record(0, {})
    for k, d in data.items():
        xx, yy = xy(d)
        total = []
        for lo in range(0, len(xx), 16):
            x = norm(xx[lo : lo + 16])
            y = center(yy[lo : lo + 16])
            if tag == "rolling":
                nx, ny = norm(rolling[0]), center(rolling[1])
            for _ in range(4):
                i = torch.randint(16, (16,), generator=gen)
                j = torch.randint(len(nx), (16,), generator=gen)
                now = loss(x, y, i)
                extra = loss(x, y, j % 16) if tag == "none" else loss(nx, ny, j)
                value = (now + extra) * 0.5
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                total.append([now.item(), extra.item()])
                if tag == "smooth":
                    with torch.no_grad():
                        for p, q in zip(ema.parameters(), net.parameters()):
                            p.lerp_(q, 0.01)
            if tag == "rolling":
                for old, u in zip(rolling, (xx, yy)):
                    old[offset : offset + 16] = u[lo : lo + 16]
                offset = (offset + 16) % len(nx)
            if (lo + 16) % 160 == 0:
                record(k + (lo + 16) / len(xx) - 1, dict(loss=np.mean(total, axis=0)))
        assert int(next(iter(opt.state.values()))["step"]) == int(ctrl["updates"]) + len(
            data[7]["ix"]
        ) // 16 * 4 * (k - 6)
    out = ema if tag == "smooth" else net
    assert torch.equal(original, original_scale)
    return out, stats, np.stack(trajectory)


def run(smoke=False):
    m, _, c = C.make(6)
    assert c["version"] == c["served_version"] == 3521
    del m
    if smoke:
        buf = xy(parts("labels6_", 38))
        buffer = {i: buf for i in MODES}
        tmp = parts("labels7_", None)
        batches = {7: {k: v[:32] for k, v in tmp.items()}}
    else:
        buffer = anchors(c)
        batches = {i: parts("labels%d_" % i, 40) for i in range(7, 11)}
    d = np.load(C.OUT / "decision.npz")
    X = (torch.tensor(d["x"]).half().float() - c["mean"]) / c["std"]
    v = A.load_parts("visual", 40)
    Y = tensor(v["with_store"][:128, :, 1])
    running = {}
    for tag in MODES:
        r = []
        for seed in SEEDS[:1] if smoke else SEEDS:
            head, stats, p = train(c, batches, buffer, X[256:384], Y, seed, tag)
            if not smoke:
                state = head.state_dict()
                torch.save(state, OUT / (tag + "_" + str(seed) + ".pt"))
                with torch.no_grad():
                    prob = distribution(head, X).numpy()
                save(f"eye_{tag}_{seed}", probs=prob, trajectory=p)
            r.append(stats)
        running[tag] = r
        output(tag, len(r), round(r[0][-1]["drift"], 4))
    if not smoke:
        write("fit", running)


if __name__ == "__main__":
    run("--smoke" in sys.argv)
