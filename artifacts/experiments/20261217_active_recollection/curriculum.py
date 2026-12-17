"""A separate test world distribution. The learned models do not receive tags, identities or scripted routes beyond options."""

from .core import D, W, torch, np, time, sys, load, save, exists, guard, log, write, cat, world, peak
from . import forks as F
from itertools import combinations
import jax

F.CUTS = (26, 62)
T = 62
N = 896


def engine(smoke):
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)["cfg"]
    episodes = D.load_split(cfg)
    seen = np.unique(np.r_[load("games")["ep"], load("hidden_games")["ep"]])
    train = np.random.default_rng(7512301).permutation(len(episodes["train"]))[:640]
    check = np.random.default_rng(7512302).permutation(np.setdiff1d(np.arange(len(episodes["dev"])), seen))[
        :256
    ]
    np.testing.assert_array_equal(len(check), 256)
    a = F.BlockType
    objects = [x.value for x in (a.TREE, a.WATER, a.STONE, a.COAL, a.IRON)]
    pairs = list(combinations(objects, 2))[1:]
    assert len(pairs) == 9 and tuple(objects[:2]) not in pairs
    run = F.compile_sim(True)
    tic = time.monotonic()
    for lo in range(0, 1 if smoke else N, 4):
        name = f"education_{lo:04d}"
        if not smoke and exists(name):
            continue
        guard()
        rows = []
        for i in range(lo, lo + (10 if smoke else 4)):
            rnd = np.random.default_rng(67051 + i)
            axis, side, first = rnd.integers(2, size=3)
            a = (3 if axis == 0 else 1) + side
            initpath, plans = F.commands(axis, side, first)
            path = np.array([5] + [a] * 6 + list(initpath[2:10]) + [0] * (T - 15), np.int32)
            if i < 640:
                ep = episodes["train"][train[i]]
                kinds = list(pairs[i % 9])
                stock = rnd.integers(1, 4, size=4, dtype=np.int32)
            else:
                ep = episodes["dev"][check[i - 640]]
                kinds = objects[:2]
                stock = None
            root, _ = D.RP._slot_keys(ep.shard, ep.slot)
            kr, kf = jax.random.split(jax.random.PRNGKey(761245 + i))
            ks = jax.random.split(kr, T)
            kf = jax.random.split(kf, 16 * 5 * 2).reshape(2, 16, 5, 2)
            for old in (0, 1):
                for flip in (0, 1):
                    tip = np.array(kinds[flip:] + kinds[:flip], np.int32)
                    calls = (root, ks, kf, path, plans, F.DIR[plans[1, 0]], F.DIR[a], tip, kinds[old])
                    v = run(*calls) if stock is None else run(*calls, stock)
                    img, move, pay, end, ach, r, d, steps, won = map(np.asarray, v)
                    assert pay[0] == 1, (kinds, flip, old, pay[:3])
                    rows.append(
                        dict(
                            serial=i,
                            mode=old,
                            layout=flip,
                            targets=tip,
                            images=img,
                            past=path,
                            plans=plans,
                            move=move,
                            pay=pay,
                            end=end,
                            earned=ach,
                            raw=r,
                            terminal=d,
                            ep=int(train[i] if i < 640 else check[i - 640]),
                        )
                    )
        out = {k: np.stack([v[k] for v in rows]) for k in rows[0]}

        def valid(t):
            status = ~out["end"][:, :t].any(1)
            for tag in ("images", "pay", "move", "past"):
                x = out[tag][:, : t + 1] if tag == "images" else out[tag][:, :t]
                if tag == "images":
                    x = x[:, 15:]
                status &= (x == x[::4].repeat(4, 0)).reshape(len(x), -1).all(1)
            goal = 6 * F.DIR[out["past"][:, 1]]
            status &= (out["move"][:, :t].sum(1) == goal).all(1)
            return status.reshape(-1, 4).all(1).repeat(4)

        out["keep"] = np.stack([valid(t) for t in F.CUTS], 1)
        if not smoke:
            save(name, **out)
        if lo % 64 == 0:
            log(lo, out["keep"].sum(0), round(time.monotonic() - tic, 2))
    if not smoke:
        summary = []
        for lo in range(0, N, 4):
            a = load(f"education_{lo:04d}")
            summary.append(
                {k: v for k, v in a.items() if k not in ("images", "pay", "move", "past", "end", "earned")}
            )
        z = cat(summary)
        save("lesson", **z)
        roles = np.where(z["serial"] < 512, 0, np.where(z["serial"] < 640, 1, 2))
        report = {
            name: z["keep"][roles == j].sum(0) // 4
            for j, name in enumerate(["train", "calibrate", "new_games"])
        }
        log(report)
        write("curriculum", report)


@torch.no_grad()
def encode(test):
    from . import replay, events

    torch.cuda.set_per_process_memory_fraction(0.4)
    m, _, _ = world()
    tic = time.monotonic()
    for lo in range(0, 1 if test else N, 4):
        name = f"played{lo:04d}"
        if exists(name) and not test:
            continue
        guard()
        q = load(f"education_{lo:04d}")
        d = replay.tape(q)
        d["first"] = torch.zeros_like(d["action"], dtype=torch.bool)
        d["first"][:, 0] = True
        event, h = events.encode(m, d)
        for tag in event:
            assert len(event[tag]) == 16
        if not test:
            save(f"events_{lo:04d}", **event)
        data = []
        for j in range(0, 16, 4):
            x = {k: v[j : j + 4] for k, v in d.items()}
            u = replay.features(m, m.cfg, x, 784033 + lo * 10 + j, test, limit=T, schedule=F.CUTS)
            u.pop("check")
            data.append(u)
        if not test:
            save(name, **cat(data))
        if lo % 64 == 0:
            log(lo, round(time.monotonic() - tic, 1), peak())


if __name__ == "__main__":
    if "--encode" in sys.argv:
        encode("--test" in sys.argv)
    else:
        engine("--test" in sys.argv)
