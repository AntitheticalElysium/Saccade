"""Where was that? Rank the entire physically available offscreen field on ordinary states."""

from .core import np, torch, S, Q, save, write, se, log, load, OLD, SEEDS
from .associate import get, geo, dataset, pan
from torch.nn import functional as F
from craftax.craftax_classic.constants import BlockType


def supports(role="dev"):
    d = dataset.dataset(role)
    ix = np.where(OLD.data(role + "_panel")["rows"][:, 2] == 0)[0]
    e, t = [d[k][ix].numpy() for k in ("ep", "t")]
    k = geo["delta"]
    box = np.max(abs(geo["offset"]), axis=0)
    off = (abs(k) > box).any(-1)
    age = d["old_time"][ix].numpy()
    known = (age >= 0) & off
    raw = dict(np.load(S.LABELS / ("s0_dev_labels.npz" if role == "dev" else "s0_train_labels.npz")))
    L = raw
    observed = np.full_like(age, -1)
    visible = np.full((len(e), 63), -1)
    episodes = pan.episodes(role == "dev")
    by = {(ep.shard, ep.slot): i for i, ep in enumerate(episodes)}
    for raw_ep, details in enumerate(Q.G.episode_grids(L)):
        game = by.get((L["ep_shard"][raw_ep], L["ep_slot"][raw_ep]), -1)
        if game == -1:
            continue
        sub = np.flatnonzero(e == game)
        p = details["pos"].astype(int)
        v = details["view"].reshape(len(p), -1).astype(int)
        g = details["grid"].reshape(len(p), -1).astype(int)
        now = t[sub]
        visible[sub] = np.where((g[now] == 0) & (np.arange(63) != 31), v[now], -1)
        row, j = np.where(known[sub])
        loc = p[now[row]] + k[j]
        when = age[sub[row], j]
        delta = loc - p[when]
        cell = (delta @ [9, 1]) + 31
        assert np.max(abs(delta), initial=0) <= 4 and (cell != 31).all()
        ok = (g[when, cell] == 0) & ((loc >= 0) & (loc < 64)).all(1)
        observed[sub[row[ok]], j[ok]] = v[when[ok], cell[ok]]
    return d, ix, e, t, observed, known, visible


@torch.no_grad()
def grade():
    d, ix, e, t, y, known, vis = supports()
    c = load("cues")
    labels = {u.value: u.name for u in BlockType if u.value > 1 and c["count"][u.value] > 0}
    ids = []
    target = []
    for k in labels:
        n = (y == k).sum(1)
        select = np.flatnonzero((n >= 1) & (known.sum(1) - n >= 3))
        ids.extend(list(select))
        target.extend([k] * len(select))
    i = np.array(ids)
    target = np.array(target)
    assert not ((y[i] == target[:, None]) & ~known[i]).any()
    absent = ~(vis[i] == target[:, None]).any(1)
    game = e[i]
    chance = (y[i] == target[:, None]).sum(1) / known[i].sum(1)
    q = torch.tensor(
        c["values"][target[:, None], np.random.default_rng(197121).integers(64, size=(len(i), 8))]
    ).float()
    rng = np.random.default_rng(3182)
    # Independent permutation for each row restricted to its exact support.
    perm = np.tile(np.arange(y.shape[1]), (len(i), 1))
    for a, mask in enumerate(known[i]):
        perm[a, mask] = rng.permutation(np.where(mask)[0])
    info = dict(e=game, idx=ix[i], key=target, eligible=known[i], truth=y[i], absent=absent, chance=chance)
    results = {}
    for key in ("old", "store", "cosine"):
        nets = [] if key == "cosine" else [get(key, s) for s in SEEDS]
        output = []
        for j in torch.arange(len(i)).split(128):
            a = i[j.numpy()]
            mem = d["old" if key == "cosine" else key][ix[a]].float()
            if nets:
                scores = torch.stack(
                    [
                        F.normalize(net.q(q[j]), dim=2)
                        @ F.normalize(net.k(mem), dim=2).transpose(1, 2)
                        * net.beta.exp()
                        for net in nets
                    ]
                ).mean(0)
            else:
                scores = F.normalize(q[j], dim=2) @ F.normalize(mem, dim=2).transpose(1, 2)
            p = scores.masked_fill(~torch.tensor(known[a])[:, None], -torch.inf).argmax(-1)
            output.append(p.numpy())
        pred = np.concatenate(output)
        info[key] = pred
        r = np.arange(len(i))[:, None]
        acc = (y[i[:, None], pred] == target[:, None]).mean(1)
        moved = (y[i[:, None], perm[r, pred]] == target[:, None]).mean(1)
        out = dict(
            all=se(game, acc, reference=chance),
            absent=se(game, acc, absent, chance),
            moved=se(game, acc, reference=moved),
            slots=se(game, known[i].sum(1)),
            items={},
        )
        for k, name in labels.items():
            m = target == k
            if m.any():
                out["items"][name] = dict(
                    any=se(game, acc, m, chance), absent=se(game, acc, m & absent, chance)
                )
        results[key] = out
        log(key, out["all"], out["absent"])
    save("where", **info)
    write("where", results)


if __name__ == "__main__":
    grade()
