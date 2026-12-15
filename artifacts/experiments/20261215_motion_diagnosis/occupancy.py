"""Read creature occupancy on the old percept, without providing this label to any world or movement model."""

import sys
import time
import numpy as np
import torch
from torch import nn
from .metrics import read, load, dump, SEEDS, eq, estimate, until, DELTA
from .lib import OUT, PARTS, init, D, T, old, live, combine, save


def metadata(cfg, split):
    with np.load(T.ROOT / cfg["memory"]["sensor"] / f"s0_{split}_labels.npz") as f:
        offsets = dict(zip(zip(f["ep_shard"], f["ep_slot"]), np.r_[0, np.cumsum(f["ep_T"] + 1)[:-1]]))
        pos = f["s_pos"]
        mob = np.zeros((len(pos), 63), bool)
        for animal in ("cows", "zombies", "skeletons"):
            mask = f["s_" + animal + "_m"].astype(bool)
            rows, cols = np.nonzero(mask)
            rel = f["s_" + animal + "_p"][rows, cols].astype(int) - pos[rows].astype(int)
            valid = (np.abs(rel) <= [3, 4]).all(1)
            idx = 31 + rel[valid] @ [9, 1]
            mob[rows[valid], idx] = True
    return mob, offsets


def fit(seed):
    torch.manual_seed(11112)
    torch.set_num_threads(3)
    cfg = T.load_cfg()
    root = OUT.parents[1] / "20261214_spatial_motion" / "run" / f"{seed}_native"
    from saccade.model import Perception

    m = Perception(cfg)
    m.load_state_dict(
        {
            k[11:]: v
            for k, v in torch.load(
                root / "world_280.pt", map_location="cpu", mmap=True, weights_only=True
            ).items()
            if k.startswith("perception.")
        }
    )
    m.eval().requires_grad_(False)
    labels, offsets = metadata(cfg, "train")
    rng = np.random.default_rng(875361)
    eps = [e for e in D.load_split(cfg)["train"] if e.T >= 40]
    chosen = rng.choice(len(eps), 384, False)
    x, y = [], []
    t0 = time.monotonic()
    for j, i in enumerate(chosen):
        e = eps[i]
        t = int(rng.integers(e.T - 38))
        z = offsets[(e.shard, e.slot)] + t
        p, v = m.periphery(torch.from_numpy(D.frames_of(e, t, t + 39)))
        x.append(torch.cat((p[:, :63], v[:, None].expand(-1, 63, -1)), dim=2).flatten(0, 1))
        y.append(labels[z : z + 40].reshape(-1))
    x = torch.cat(x)
    y = torch.from_numpy(np.concatenate(y)).float()
    mu = x.mean(0)
    sigma = x.std(0).clamp_min(0.01)
    x = (x - mu) / sigma
    net = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    print("fit", seed, len(x), int(y.sum()), round(time.monotonic() - t0, 1), flush=True)
    for i in range(1400):
        ix = torch.randint(len(x), (1536,))
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[ix])[:, 0], y[ix])
        loss.backward()
        opt.step()
    print("done", seed, round(time.monotonic() - t0, 1), flush=True)
    torch.save((mu, sigma, net.state_dict()), OUT / f"mob_{seed}.pt")
    dump(
        f"occupancy_fit_{seed}",
        dict(
            train_games=384,
            cells=len(x),
            occupied=int(y.sum()),
            sec=time.monotonic() - t0,
            episodes=[eps[i].key for i in chosen],
        ),
    )


@torch.no_grad()
def test(seed):
    w = init(seed)
    mu, sigma, state = torch.load(OUT / f"mob_{seed}.pt", map_location="cuda", weights_only=True)
    net = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1)).cuda()
    net.load_state_dict(state)
    net.eval()

    def score(p, v):
        z = torch.cat((p[:, :63].float(), v[:, None].float().expand(-1, 63, -1)), dim=-1)
        return net((z - mu) / sigma)[:, :, 0].sigmoid().cpu().numpy()

    panel = "extra"
    eps = {e.key: e for e in D.load_split(w.cfg)["dev"]}
    items = read("extra_games")
    labels, bases = metadata(w.cfg, "dev")
    saved = []
    t0 = time.monotonic()
    src = load(f"extra_{seed}_extra")
    for left in range(0, len(items), 8):
        dest = PARTS / f"occupancy_{seed}_{left}.npz"
        if dest.exists():
            saved.append(dict(np.load(dest)))
            continue
        group = items[left : left + 8]
        games = [eps[e["key"]] for e in group]
        offsets = [e["offset"] for e in group]
        warm = 96
        baseix = np.array([bases[e.shard, e.slot] + o for e, o in zip(games, offsets)])
        c = live.gather(w, games, offsets, warm + 15, old.seedof(panel, left, "fix"))
        c["first"][:, 0] = True
        st = w.prefix(c, warm, old.seedof(panel, left, "warm"))
        with T.autocast(w.device, w.cfg):
            p, v = w.m.perception.periphery(c["frames"][:, warm - 1 : -1])
        batch = []
        for h in range(15):
            t = warm + h
            score1 = score(st.p[:, 0], st.v[:, 0])
            score2 = score(p[:, h], v[:, h])
            actual = labels[baseix + t - 1]
            sl = slice(left * 15 + h * 8, left * 15 + h * 8 + 8)
            inds = src["episode"][sl]
            assert list(inds) == [e.key for e in games]
            batch.append(dict(episode=inds, h=src["h"][sl], dream=score1, real=score2, truth=actual))
            a = c["prev_action"][:, t : t + 1]
            step = w.sampled_step(st, a, old.seedof(panel, left, 0, h, "motion"))
            out = w.generate(st, c, t, step, old.seedof(panel, left, 0, h, "dream"))
            for key, value in [
                ("native_step", step[:, 0]),
                ("native_fix", out[3][0][:, 0]),
                ("native_nll", out[4]),
            ]:
                np.testing.assert_array_equal(src[key][sl], value.cpu().numpy())
        batch = combine(batch)
        save(dest, **batch)
        saved.append(batch)
        print(seed, left + 8, "of", len(items), round(time.monotonic() - t0, 1), flush=True)
    save(OUT / f"occupancy_{seed}.npz", **combine(saved))


def report():
    from .trajectory import select as trajectories
    from .attribute import labels

    d = trajectories(False, True)
    arrays = [load(f"occupancy_{s}") for s in SEEDS]
    q = {}
    for i, (s, z) in enumerate(zip(SEEDS, arrays)):
        ix = np.lexsort((z["h"], z["episode"])).reshape(-1, 15)
        for k in z:
            if k not in q:
                q[k] = np.empty((384, 15, *z[k].shape[1:]), z[k].dtype)
            q[k][i::2] = z[k][ix]
        assert not set(read(f"occupancy_fit_{s}")["episodes"]) & set(d["episode"][:, 0])
    np.testing.assert_array_equal(q["episode"], d["episode"])
    np.testing.assert_array_equal(q["h"], d["h"])
    cause, cell, terrain, change = labels(d, True)

    def at(z):
        return np.take_along_axis(z, cell[:, :, None], axis=2).squeeze(2)

    target = at(q["truth"])
    real = at(q["real"])
    guess = at(q["dream"])
    restored = at(d["sub_hit"])
    miss = ~eq(d["native_step"], d["actual"])
    risk = until(miss)
    first = risk & miss & (cause != "other")
    active = cause != "other"
    ep = q["episode"][:, 0]
    assert target[cause == "creature"].all()
    assert (~target[cause == "moved"]).all()
    result = {}
    for threshold in [0.2, 0.5, 0.8]:
        z = {}

        def check(name, mask, truth, p):
            pos = p >= threshold
            z[name] = dict(
                recall=estimate(ep, pos, truth & mask),
                fpr=estimate(ep, pos, (~truth) & mask),
                precision=estimate(ep, truth, pos & mask),
                n=int(mask.sum()),
            )

        check("all_real", np.ones_like(q["truth"], bool), q["truth"], q["real"])
        check("target_real", active, target, real)
        check("correct_steps", active & risk & ~miss, target, guess)
        for name, select in [
            ("all", first),
            (
                "no_prior_disagreement",
                first
                & until(
                    (~eq(DELTA[d["native_tok"]], d["native_step"]))
                    | (~eq(DELTA[d["native_cls"]], d["native_step"]))
                ),
            ),
            ("successful_moves", first & (cause == "moved")),
            ("missed_creature", first & (cause == "creature")),
            ("blocked_terrain", first & (cause == "terrain")),
            ("restored", first & restored),
            ("working_moves", risk & ~miss & (cause == "moved")),
            ("working_creature", risk & ~miss & (cause == "creature")),
        ]:
            pos = guess >= threshold
            differs = pos != target
            z[name] = dict(
                n=int(select.sum()),
                games=int(len(set(ep[np.where(select)[0]]))),
                real_present=int(target[select].sum()),
                real_decoded=int((real[select] >= threshold).sum()),
                dream_decoded=int(pos[select].sum()),
                wrong=int(differs[select].sum()),
                inconsistent=estimate(ep, differs, select),
                restored=int((select & restored & differs).sum()),
                real_supported=int((select & differs & ((real >= threshold) == target)).sum()),
                median=float(np.median(guess[select])) if select.any() else None,
            )
        result[str(threshold)] = z
    dump("occupancy", result)
    r = result["0.5"]
    print(r["target_real"])
    print(r["successful_moves"], r["missed_creature"])


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        for s in SEEDS:
            fit(s)
    elif sys.argv[1] == "score":
        report()
    else:
        test(int(sys.argv[1]))
