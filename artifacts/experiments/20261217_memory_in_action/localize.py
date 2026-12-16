"""Where does the final read actually go? Remove tokens only at that step, preserving the preceding imagined path."""

from .core import np, torch, restore, save, read, write, measure, log, OLD, RUN, sys
from .dataset import branch, dataset
from .sweep import SEEDS, rebuild


@torch.no_grad()
def last(net, d, i, plan, sites):
    memo = {}

    def state(m, x, v):
        memo["field"] = v

    def intent(m, x, v):
        memo["x"] = v

    def sweep(m, x, v):
        memo["before"] = x[1]

    hooks = [
        layer.register_forward_hook(cb)
        for layer, cb in zip((net.field, net.intent, net.cell), (state, intent, sweep))
    ]
    total, r, m, a = net(d, i, plan, detail=True)
    for hook in hooks:
        hook.remove()
    B, N, H = plan.shape
    past = memo["before"]
    _, key, value, ok = memo["field"]
    phase = net.field.phase0(B, N)
    for step in m.unbind(2)[:-1]:
        phase = net.field.turn(phase, step.softmax(-1) @ net.field.wave)
    predicted = m[:, :, :-1].softmax(-1) @ net.field.motion
    x = memo["x"]
    c, w = net.ask(x).unflatten(-1, (3, 96)).split((32, 64), -1)
    weights = net.field.turn(w, phase[:, :, None])
    q = c.flatten(1, 2) @ key.transpose(1, 2) / (32**0.5) + (weights.flatten(1, 2) @ net.field.phase.T) / (
        32**0.5
    )
    logits = q.masked_fill(~ok[:, None], -torch.inf)

    def forecast(scores, with_map=False):
        att = torch.cat([scores, net.gate(x).reshape(B, -1, 1)], -1).softmax(-1)[..., :-1]
        seen = (att @ value).reshape(B, N, -1)
        inp = net.combine(torch.cat([x, seen], -1))
        h = net.cell(inp.flatten(0, 1), past).view(B, N, -1)
        predicted = net.score(torch.cat([inp, h], -1)).squeeze(-1)
        if with_map:
            return predicted, att.unflatten(1, (N, 3)).mean(2)
        return predicted

    torch.testing.assert_close(forecast(logits), r[:, :, -1], rtol=2e-5, atol=2e-5)
    out = dict(raw=r[:, :, -1], scores=total, shift=predicted, attention=a.mean(3), peak=a[:, :, -1].amax(2))
    # Counterfactual pointer only at the final query; the earlier recurrent state is unchanged.
    nominal = net.field.phase0(B, N)
    for cmd in plan[:, :, :-1].unbind(2):
        nominal = net.field.turn(nominal, net.field.wave[net.field.mu[cmd].argmax(-1)])
    aimed = net.field.turn(w, nominal[:, :, None])
    redirected = (
        c.flatten(1, 2) @ key.transpose(1, 2) / (32**0.5)
        + (aimed.flatten(1, 2) @ net.field.phase.T) / (32**0.5)
    ).masked_fill(~ok[:, None], -torch.inf)
    last_value, last_att = forecast(redirected, True)
    out["redirected"] = last_value
    out["alternate"] = last_att
    for k, s in sites.items():
        out["valid_" + k] = ok.gather(1, s)
        out["without_" + k] = forecast(
            logits.scatter(2, s[:, :, None].expand(-1, -1, 3).reshape(B, 3 * N, 1), -torch.inf)
        )
    return {k: v.numpy() for k, v in out.items()}


def run():
    z = branch("dev", "7")
    e = z["rows"][:, 0].numpy()
    _, idx = np.unique(e, return_index=True)
    rows = z["index"][idx]
    offers = z["plans"][idx]
    geo = restore("camera")
    loc = geo["delta"]
    emp = torch.load(OLD.PAST / "effect16201.pt", weights_only=True, map_location="cpu")["emp"].numpy()
    truth = [dict(np.load(p)) for p in sorted(RUN.glob("engine_dev7_????.npz"))]
    delta = np.concatenate([k["delta"] for k in truth])[idx, :, :, :-1]
    dead = np.concatenate([k["end"] for k in truth])[idx, :, :, :-1].any(-1)
    advance = delta.sum(-2)
    stable = (advance == advance[:, :, :1]).all((2, 3)) & ~dead.any(2)
    old = emp[offers.numpy()[:, :, :-1]]
    heading = old[:, :, -1, :]
    actual = advance[:, :, 0] + heading
    linear = old.sum(2) + heading

    def index(w):
        a = (w[:, :, None] == loc).all(3)
        assert a.any(2).all()
        return torch.tensor(a.argmax(-1))

    sites = dict(actual=index(actual), nominal=index(linear))
    d = dataset("dev")
    tags = {}
    for seed in SEEDS:
        net = rebuild(read("selection_old")["winner"], seed, "old", "cpu")
        data = []
        for j in torch.arange(len(idx)).split(96):
            data.append(last(net, d, rows[j], offers[j], {k: v[j] for k, v in sites.items()}))
        for k in data[0]:
            tags.setdefault(k, []).append(np.concatenate([v[k] for v in data]))
        log(seed)
    save(
        "locate",
        e=e[idx],
        idx=idx,
        stable=stable,
        loc=loc,
        actual=sites["actual"].numpy(),
        nominal=sites["nominal"].numpy(),
        delta=delta[:, :, 0],
        plans=offers.numpy(),
        payoff=z["r"][idx, :, -1].numpy(),
        **{k: np.stack(v) for k, v in tags.items()},
    )


def report():
    v = restore("locate")
    e = v["e"]
    q = v["stable"]
    wt = v["attention"][:, :, :, -1]
    m = q & (v["actual"] != v["nominal"]) & v["valid_actual"][0] & v["valid_nominal"][0]
    masks = {"separating": m, "all": q, "same": q & (v["actual"] == v["nominal"])}
    info = {}
    for k in ("actual", "nominal"):
        t = v[k][None, ..., None]
        d = v["without_" + k]
        response = (abs(d - v["payoff"]) - abs(v["raw"] - v["payoff"])).mean(0)
        info[k] = dict(
            mass=np.take_along_axis(wt, t, -1)[..., 0].mean(0),
            top=(wt.argmax(3) == v[k]).mean(0),
            peak=np.take_along_axis(v["peak"], t, -1)[..., 0].mean(0),
            reaction=abs(d - v["raw"]).mean(0),
            harm=response,
        )
    stats = {}
    for key, b in masks.items():
        stats[key] = {n: measure(e, x, b, info["nominal"][n]) for n, x in info["actual"].items()}
    a, b = v["loc"][v["actual"]], v["loc"][v["nominal"]]
    ok1 = np.isin(a @ [65, 1], restore("camera")["offset"] @ [65, 1])
    ok2 = np.isin(b @ [65, 1], restore("camera")["offset"] @ [65, 1])
    conditions = dict(
        all=m,
        equal_distance=m & (abs(a).sum(-1) == abs(b).sum(-1)),
        farther=m & (abs(a).sum(-1) > abs(b).sum(-1)),
        hidden=m & ~ok1,
        both_visible=m & ok1 & ok2,
    )
    extra = {}
    for name, sel in conditions.items():
        x = v["alternate"]

        def mass(target):
            return np.take_along_axis(x, v[target][None, ..., None], -1)[..., 0].mean(0)

        extra[name] = dict(
            current=measure(e, info["actual"]["mass"], sel, info["nominal"]["mass"]),
            after=measure(e, mass("actual"), sel, mass("nominal")),
            cost=measure(
                e, abs(v["redirected"] - v["payoff"]).mean(0), sel, abs(v["raw"] - v["payoff"]).mean(0)
            ),
            influence=measure(e, info["actual"]["reaction"], sel, info["nominal"]["reaction"]),
        )
    write("pointer", extra)
    write("localization", stats)
    log(stats["separating"])


if __name__ == "__main__":
    if "--report" not in sys.argv:
        run()
    report()
