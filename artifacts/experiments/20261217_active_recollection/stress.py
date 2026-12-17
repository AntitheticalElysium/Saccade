"""Factor held-out pairing apart from the unusual equipment and from repeated actions."""

from .core import (
    D,
    W,
    torch,
    np,
    log,
    time,
    save,
    cat,
    load,
    guard,
    sys,
    exists,
    world,
    DEV,
)
from . import forks as F, replay, events
import jax
from itertools import combinations

N = 128
T = 26
TYPES = ["familiar", "stock", "bare", "stock_again", "bare_again"]


def engine(test):
    F.CUTS = (17, T)
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)["cfg"]
    eps = D.load_split(cfg)["dev"]
    prior = load("lesson")
    skip = np.unique(
        np.r_[load("games")["ep"], load("hidden_games")["ep"], prior["ep"][prior["serial"] >= 640]]
    )
    assert len(skip) == 768
    order = np.random.default_rng(2319201).permutation(np.setdiff1d(np.arange(len(eps)), skip))[:N]
    items = [
        x.value
        for x in [F.BlockType.TREE, F.BlockType.WATER, F.BlockType.STONE, F.BlockType.COAL, F.BlockType.IRON]
    ]
    pairs = list(combinations(items, 2))[1:]
    sim = F.compile_sim(True)
    tic = time.monotonic()
    for i in range(0, 4 if test else N, 4):
        name = f"factor_{i:04}"
        if exists(name) and not test:
            continue
        cases = []
        for j in range(i, i + 4):
            idx = order[j]
            ep = eps[idx]
            root, _ = D.RP._slot_keys(ep.shard, ep.slot)
            r = np.random.default_rng(420149 + j)
            axis, side, first = r.integers(2, size=3)
            a = (3 if axis == 0 else 1) + side
            buf, options = F.commands(axis, side, first)
            stock = r.integers(1, 4, size=4, dtype="i")
            u, v = jax.random.split(jax.random.PRNGKey(753896 + j))
            rnd = jax.random.split(u, T)
            future = jax.random.split(v, 2 * 16 * 5).reshape(2, 16, 5, 2)
            for k, flag in enumerate(TYPES):
                pair = items[:2] if k else list(pairs[j % 9])
                seq = np.array([5] + [a] * 6 + list(buf[2:10]) + [0] * (T - 15), np.int32)
                if k >= 3:
                    seq[[15, 17, 19, 21]] = 5
                for old in (0, 1):
                    for flip in (0, 1):
                        tip = np.array(pair[flip:] + pair[:flip], np.int32)
                        res = sim(
                            root,
                            rnd,
                            future,
                            seq,
                            options,
                            F.DIR[options[1, 0]],
                            F.DIR[a],
                            tip,
                            pair[old],
                            None if flag.startswith("bare") else stock,
                        )
                        img, move, pay, end, ach, reward, done, *_ = map(np.asarray, res)
                        assert pay[0] == 1
                        cases.append(
                            dict(
                                serial=j,
                                ep=idx,
                                group=k,
                                images=img,
                                past=seq,
                                plans=options,
                                move=move,
                                pay=pay,
                                end=end,
                                raw=reward[-1],
                                death=done[-1],
                            )
                        )
        x = {k: np.stack([v[k] for v in cases]) for k in cases[0]}
        ok = ~x["end"].any(1) & (x["move"].sum(1) == 6 * F.DIR[x["past"][:, 1]]).all(1)
        for k in ("images", "move", "pay", "past"):
            v = x[k][:, 15:] if k == "images" else x[k]
            ok &= (v == v[::4].repeat(4, 0)).reshape(len(ok), -1).all(1)
        ok &= (x["pay"][:, [15, 17, 19, 21]] == 0).all(1)
        x["ok"] = ok.reshape(-1, 4).all(1).repeat(4)
        if not test:
            save(name, **x)
        if i % 32 == 0:
            log(i, x["ok"].reshape(4, len(TYPES), 4)[:, :, 0].sum(0), round(time.monotonic() - tic, 1))


@torch.no_grad()
def encode(test, cpu):
    device = "cpu" if cpu else DEV
    if cpu:
        from importlib import import_module

        import_module("artifacts.experiments.20261216_ap1_integration.common")
        events.DEV = replay.DEV = device
    else:
        torch.cuda.set_per_process_memory_fraction(0.32)
    model, _, _ = world(device)
    tic = time.monotonic()
    for i in range(0, 4 if test else N, 4):
        name = f"factor_stim_{i:04}"
        if exists(name) and not test:
            continue
        guard()
        x = load(f"factor_{i:04}")
        d = replay.tape(x)
        d["first"] = torch.zeros_like(d["action"], dtype=torch.bool)
        d["first"][:, 0] = True
        d["fixation"] = (
            d["fixation"]
            .reshape(4, -1, T + 1, 2)[:, :1]
            .expand(-1, 4 * len(TYPES), -1, -1)
            .reshape(-1, T + 1, 2)
        )
        representations = []
        for v in range(0, len(x["ep"]), 20):
            chunk = {k: a[v : v + 20] for k, a in d.items()}
            event = events.encode(model, chunk)[0]
            p = model.perception.periphery(chunk["frames"])[0]
            sub = []
            for lo in range(0, 20, 4):
                features = replay.features(
                    model,
                    model.cfg,
                    {k: a[lo : lo + 4] for k, a in chunk.items()},
                    5874 + i * 400 + v,
                    False,
                    limit=T,
                    schedule=[T],
                )
                features.pop("check")
                sub.append(features)
            reps = cat(sub)
            reps.update(event=event["x"], sensory=p.half().cpu().numpy())
            representations.append(reps)
        if not test:
            save(name, **cat(representations))
        if test or i % 8 == 0:
            log(i, round(time.monotonic() - tic, 2))


if __name__ == "__main__":
    test = "--test" in sys.argv
    if "--encode" in sys.argv:
        encode(test, "--cpu" in sys.argv)
    else:
        engine(test)
