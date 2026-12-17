"""No refitting. Apply the controlled reader to 8 unconstrained 7-command futures from actual game histories."""

from .core import torch, np, world, D, SEEDS, load, save, log, RUN, write, se, exists, time, guard
from . import episodes, match, relate
import torch.nn.functional as F


@torch.no_grad()
def memory():
    if not exists("ordinary_inputs"):
        m, cfg, split = world("cpu")
        eps = split["dev"]
        data = load("event_dev")
        assert (data["ep"] == np.arange(len(eps))).all()
        cache = torch.zeros(len(eps), 256, 81, 16, dtype=torch.float16)
        for i, episode in enumerate(eps):
            k = min(episode.T, 256)
            px = torch.tensor(D.frames_of(episode, 0, k - 1))
            cache[i, :k] = m.perception.periphery(px)[0].half()
            np.testing.assert_array_equal(
                D.episode_fields(episode)["actions_taken"].numpy()[:k], data["a"][i, :k]
            )
        save("ordinary_inputs", states=cache.numpy())
    return torch.tensor(load("ordinary_inputs")["states"])


@torch.no_grad()
def run():
    p = memory()
    d, z = episodes.split("p", "q", "dev")
    events = load("event_dev")
    scored = load("event_scores_p_dev_q")
    f = load("offers_p_dev_q")
    ids = z["index"]
    torch.testing.assert_close(d["ep"][ids].long(), torch.tensor(f["e"]).long())
    torch.testing.assert_close(d["t"][ids].long(), torch.tensor(f["t"]).long())
    assert np.max(f["t"]) < 256
    table = {}
    for s, seed in zip(SEEDS, episodes.SEEDS):
        guard()
        base = episodes.sweep.rebuild("store:forecast_detach", seed, "p", "cpu")
        net = match.Match()
        net.load_state_dict(
            torch.load(RUN / f"matching_{s}_learned.pt", map_location="cpu", weights_only=True)["state"]
        )
        net.eval()
        code = relate.binding(s, False)
        out = {"full": [], "empty": [], "backbone": []}
        start = time.monotonic()
        for i in torch.arange(len(ids)).split(32):
            g = ids[i]
            plans = z["plans"][i]
            prior = base(d, g, plans, detail=True)
            weights = prior[-1]
            u = F.normalize(code.k(d["store"][g].float()), dim=-1) * (d["old_time"][g] >= 0)[..., None]
            query = (weights.flatten(1, 3) @ u).half().float()
            e = f["e"][i]
            t = f["t"][i]
            labels, mask = match.groups(dict(command=events["a"][e], pay=events["r"][e]), t, "intact")
            sl = labels
            strength = net.event(torch.cat([net.cmd(sl[:, :, 0].long()), sl[:, :, 1:]], -1)).squeeze(-1).exp()
            norm = (strength * mask.sum(-1)).sum(-1, keepdim=True) + net.null.exp()
            sensory = F.normalize(code.q(p[e, : max(t)].float()), dim=-1)
            stored = (mask[:, :, : max(t)] @ sensory.flatten(2)).view(len(i), -1, 81, 64)
            score = (
                (query @ stored.flatten(1, 2).transpose(1, 2))
                .view(len(i), query.size(1), -1, 81)
                .transpose(1, 2)
                .contiguous()
                .half()
            )
            sim = ((strength / norm)[:, None] @ score.float().flatten(2)).view(*plans.shape, -1)
            out["backbone"].append(prior[0].numpy())
            for key in ["full", "empty"]:
                v = sim if key == "full" else sim * 0
                y = net.head(torch.cat([v, prior[1][..., None], net.cmd(plans)], -1)).squeeze(-1) + prior[1]
                out[key].append((y * 0.997 ** torch.arange(y.size(2))).sum(-1).numpy())
        log("complete", s, round(time.monotonic() - start, 1))
        for label, values in out.items():
            table.setdefault(label, []).append(np.concatenate(values))
    y = scored["y"]
    x = {k: np.stack(v) for k, v in table.items()}
    np.testing.assert_allclose(x["backbone"], scored["frozen"], rtol=0.001, atol=0.0001)
    save("unstructured", ep=f["e"], y=y, **x)
    table = {}
    e = f["e"]
    for k, a in x.items():

        def pay(b):
            return y[np.arange(len(e)), b.argmax(2)].mean(0)

        table[k] = dict(
            pay=se(e, pay(a), reference=pay(x["backbone"])),
            flip=se(e, (a.argmax(2) != x["backbone"].argmax(2)).mean(0)),
            mse=se(e, ((a - y) ** 2).mean((0, 2)), reference=((x["backbone"] - y) ** 2).mean((0, 2))),
        )
        log(k, table[k]["pay"])
    write("unstructured", table)


if __name__ == "__main__":
    run()
