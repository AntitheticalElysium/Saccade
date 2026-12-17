"""Remove both the inventory shortcut and the visible trace of the previously paid site."""

from .core import torch, np, save, load, log, cat, write, guard, time, exists, W, D, sys, world, peak
from . import forks as F
import jax

CUTS = (26, 62, 142)
F.CUTS = CUTS


def assemble(smoke):
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)["cfg"]
    eps = D.load_split(cfg)["dev"]
    order = np.random.default_rng(170922).permutation(len(eps))[F.N : 2 * F.N]
    assert not set(order) & set(load("games")["ep"])
    run = F.compile_sim(True)
    tic = time.monotonic()
    for lo in range(0, 1 if smoke else F.N, 4):
        name = f"hidden_game_{lo:04}"
        if exists(name) and not smoke:
            continue
        guard()
        out = []
        for j in range(lo, lo + (2 if smoke else 4)):
            ep = order[j]
            a = (3 if j % 2 == 0 else 1) + (j // 2) % 2
            x, choices = F.commands(j % 2, (j // 2) % 2, (j // 4) % 2)
            path = np.array([5] + [a] * 6 + list(x[2:10]) + [0] * (F.H - 15), np.int32)
            root, _ = D.RP._slot_keys(eps[ep].shard, eps[ep].slot)
            kr, kf = jax.random.split(jax.random.PRNGKey(178033 + int(ep)))
            ks = jax.random.split(kr, F.H)
            kf = jax.random.split(kf, 16 * 5 * 3).reshape(3, 16, 5, 2)
            kinds = [F.BlockType.TREE.value, F.BlockType.WATER.value]
            for old in (0, 1):
                for flip in (0, 1):
                    tip = np.array(kinds[flip:] + kinds[:flip], np.int32)
                    result = run(root, ks, kf, path, choices, F.DIR[choices[1, 0]], F.DIR[a], tip, kinds[old])
                    rgb, delta, pay, end, ach, r, d, steps, won = map(np.asarray, result)
                    assert (
                        pay[0] == 1
                        and ach[0, [F.Achievement.COLLECT_WOOD.value, F.Achievement.COLLECT_DRINK.value][old]]
                    )
                    out.append(
                        dict(
                            ep=int(ep),
                            serial=j,
                            mode=old,
                            layout=flip,
                            axis=j % 2,
                            side=a,
                            targets=tip,
                            past=path,
                            plans=choices,
                            images=rgb,
                            move=delta,
                            pay=pay,
                            end=end,
                            earned=ach,
                            raw=r,
                            terminal=d,
                        )
                    )
        data = {k: np.stack([v[k] for v in out]) for k in out[0]}
        if smoke:
            imgs = data["images"]
            log(data["move"][0, :15], data["pay"][:, :2], data["raw"][:, :, :, 0, -1])
            for j in [1, 2, 3]:
                log(j, np.where(np.any(imgs[0] != imgs[j], axis=(1, 2, 3)))[0][:30])
            assert np.array_equal(imgs[0, 15:27], imgs[3, 15:27])
        else:
            save(name, **data)
        if lo % 32 == 0:
            log(lo, round(time.monotonic() - tic, 2))


def panel():
    parts = []
    for k in range(0, F.N, 4):
        x = load(f"hidden_game_{k:04}")
        match = {}
        for key in ["images", "move", "pay", "end", "past"]:
            a = x.pop(key) if key == "images" else x[key]
            match[key] = (
                np.any(a != np.repeat(a[::4], 4, axis=0), axis=tuple(range(2, a.ndim)))
                if a.ndim > 2
                else a != np.repeat(a[::4], 4, axis=0)
            )
        x["pixel"] = match.pop("images")
        x["other"] = np.any(list(match.values()), axis=0)
        parts.append(x)
    d = cat(parts)
    y = (
        (d["raw"] * ((d["terminal"].cumsum(-1) - d["terminal"]) == 0) * 0.997 ** np.arange(5))
        .sum(-1)
        .mean(-1)
    )
    d["y"] = y
    report = {}
    keep = []
    for i, t in enumerate(CUTS):
        alive = ~d["end"][:, :t].any(1)
        same = ~d["pixel"][:, 15 : t + 1].any(1)
        control = ~d["other"][:, :t].any(1)
        centered = (d["move"][:, :t].sum(1) == 6 * F.DIR[d["side"]]).all(1)
        eligible = (alive & same & control & centered).reshape(-1, 4).all(1)
        take = np.repeat(eligible, 4)
        keep.append(take)
        gap = np.ptp(y[:, i], axis=1) > 0.2
        winner = y[:, i].argmax(1)
        ok = gap & (winner == (1 ^ d["layout"] ^ d["mode"]))
        full = eligible & ok.reshape(-1, 4).all(1)
        report[t] = dict(
            total=len(eligible),
            kept=int(eligible.sum()),
            distinct=int(full.sum()),
            uniform=float(y[take, i].mean()),
            upper=float(y[take, i].max(1).mean()),
        )
        log(t, report[t])
    d["equal"] = np.stack(keep, 1)
    save("hidden_games", **d)
    write("hidden_games", report)


@torch.no_grad()
def acquire():
    from . import replay

    torch.cuda.set_per_process_memory_fraction(0.44)
    m, cfg, _ = world()
    tic = time.monotonic()
    for lo in range(0, F.N, 4):
        dest = f"hidden_stim_{lo:04}"
        if exists(dest):
            continue
        guard()
        v = load(f"hidden_game_{lo:04}")
        d = replay.tape(v)
        rows = []
        for k in range(0, len(v["ep"]), 4):
            x = {a: b[k : k + 4] for a, b in d.items()}
            features = replay.features(m, cfg, x, 827341 + lo * 10 + k, schedule=CUTS)
            features.pop("check")
            rows.append(features)
        save(dest, **cat(rows))
        if lo % 32 == 0:
            log(lo, round(time.monotonic() - tic, 2), peak())


if __name__ == "__main__":
    if "--read" in sys.argv:
        acquire()
    elif "--score" in sys.argv:
        from . import scenario

        scenario.CUTS = CUTS
        scenario.grade("hidden_")
    elif "--report" in sys.argv:
        panel()
    else:
        assemble("--test" in sys.argv)
        if "--test" not in sys.argv:
            panel()
