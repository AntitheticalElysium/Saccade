"""Cross the two event curricula with and without calibration of the value function."""

from .core import torch, np, load, write, save, se, SEEDS, RUN, log
from .match import Match


def load_model(name, s):
    net = Match()
    net.load_state_dict(
        torch.load(RUN / f"tuned_{name}_{s}.pt", weights_only=True, map_location="cpu")["state"]
    )
    return net


@torch.no_grad()
def weights(a, r, valid, tag, s):
    m = load_model(tag, s)
    x = torch.cat([m.cmd(torch.tensor(a.astype(int))), torch.tensor(r).float()[:, :, None]], 2)
    w = m.event(x).squeeze(-1).exp().numpy() * valid
    return w / (w.sum(1, keepdims=True) + m.null.exp().item())


def main():
    n = load("event_dev")
    ep = n["ep"]
    offers = load("offers_p_dev_q")
    e = offers["e"]
    t = offers["t"]
    assert np.array_equal(ep[e], e)
    ok = np.arange(256)[None] < t[:, None]
    a = n["a"][e]
    r = n["r"][e]
    reps = (ok & (r > 0)).sum(1)
    do = (ok & (r > 0) & (a == 5)).sum(1)
    report = {}
    raw = dict(e=e, positive=reps, interactions=do)
    for mode in ["ordinary", "exposed"]:
        z = load(f"utility_{mode}_test")
        y = z["y"]
        np.testing.assert_array_equal(z["e"], e)
        for key in ["correct", "same_value", "self", "frozen", "exercise", "previous"]:
            b = z[key].argmax(2)
            g = mode + "_" + key
            raw[g] = y[np.arange(len(y)), b].mean(0)
            raw[g + "_error"] = ((z[key] - y) ** 2).mean((0, 2))
            raw[g + "_contrast"] = np.var(z[key] - y, axis=2).mean(0)
        wm = np.stack([weights(a, r, ok, mode, s) for s in SEEDS])
        raw[mode + "_rewarded"] = (wm * (r > 0)).sum(2).mean(0)
        raw[mode + "_rewarded_interactions"] = (wm * ((r > 0) & (a == 5))).sum(2).mean(0)
        raw[mode + "_total"] = wm.sum(2).mean(0)
    for k in ["self", "frozen", "previous"]:
        np.testing.assert_allclose(raw["ordinary_" + k], raw["exposed_" + k])
    for label, mask in [
        ("all", t >= 0),
        ("none", reps == 0),
        ("one", reps == 1),
        ("several", reps > 1),
        ("several_interactions", do > 1),
    ]:
        pairs = {}
        for metric in ("correct", "same_value", "exercise", "rewarded", "rewarded_interactions", "total"):
            for expr in (
                [metric, metric + "_contrast", metric + "_error"]
                if metric in ("correct", "same_value", "exercise")
                else [metric]
            ):
                pairs[expr] = se(e, raw["exposed_" + expr], mask, raw["ordinary_" + expr])
        for k in ["self", "previous", "frozen"]:
            pairs["vs_" + k] = se(e, raw["exposed_correct"], mask, raw["exposed_" + k])
        report[label] = pairs
        log(label, pairs["correct"], pairs["rewarded_interactions"])
    save("adjusted_decision", **raw)
    write("adjusted_decision", report)


if __name__ == "__main__":
    main()
