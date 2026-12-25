"""Real simulator encounters with ambiguity. Preserve all previous model weights except event selection."""

from .core import D, W, torch, np, log, time, save, load, guard, sys, exists, world
from . import forks as F, replay
from itertools import combinations
import jax

N = 736
LATE = "--late" in sys.argv
T = 36 if LATE else 26
DATA = "late" if LATE else "attempt"


def engine():
    F.CUTS = (17, T)
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)["cfg"]
    split = D.load_split(cfg)
    lesson = load("lesson")
    used = np.unique(
        np.r_[
            load("games")["ep"],
            load("hidden_games")["ep"],
            lesson["ep"][lesson["serial"] >= 640],
            *[load(f"factor_{i:04}")["ep"] for i in range(0, 128, 4)],
        ]
    )
    assert len(used) == 896
    order = np.random.default_rng(286451).permutation(np.setdiff1d(np.arange(len(split["dev"])), used))[:96]
    items = [
        x.value
        for x in [F.BlockType.TREE, F.BlockType.WATER, F.BlockType.STONE, F.BlockType.COAL, F.BlockType.IRON]
    ]
    pairs = list(combinations(items, 2))[1:]
    sim = F.compile_sim(True)
    tic = time.monotonic()
    for i in range(640 if LATE else 0, N, 8):
        name = f"{DATA}_{i:04}"
        if exists(name):
            continue
        cases = []
        guard()
        for j in range(i, i + 8):
            dev = j >= 640
            idx = order[j - 640] if dev else lesson["ep"][j * 4]
            ep = split["dev" if dev else "train"][idx]
            root, _ = D.RP._slot_keys(ep.shard, ep.slot)
            r = np.random.default_rng((91236255 if dev else 67051) + j)
            axis, side, order1 = r.integers(2, size=3)
            a = (3 if axis == 0 else 1) + side
            buf, options = F.commands(axis, side, order1)
            stock = None if dev else r.integers(1, 4, size=4, dtype="i")
            pair = items[:2] if dev else list(pairs[j % 9])
            if not dev:
                np.testing.assert_array_equal(lesson["targets"][j * 4], pair)
                np.testing.assert_array_equal(lesson["plans"][j * 4], options)
            u, v = jax.random.split(jax.random.PRNGKey((3851221 if dev else 761245) + j))
            rnd = jax.random.split(u, 26 if dev else 62)[:T]
            if LATE:
                rnd = jax.numpy.concatenate([rnd, jax.random.split(jax.random.PRNGKey(651771 + j), T - 26)])
            future = jax.random.split(v, 2 * 16 * 5).reshape(2, 16, 5, 2)[0:1].repeat(2, 0)
            extra = np.random.default_rng(589198 + j)
            delay = int(extra.integers(1, 5)) if dev else 0
            n = int(extra.integers(5, 8) if dev else extra.integers(1, 4))
            places = extra.choice(np.arange(15 + delay, 26), size=n, replace=False)
            seq = np.array([0] * delay + [5] + [a] * 6 + list(buf[2:10]) + [0] * (T - 15 - delay), np.int32)
            seq[places] = 5
            for old in (0, 1):
                for flip in (0, 1):
                    tip = np.array(pair[flip:] + pair[:flip], np.int32)
                    res = sim(
                        root, rnd, future, seq, options, F.DIR[options[1, 0]], F.DIR[a], tip, pair[old], stock
                    )
                    img, move, pay, end, ach, reward, done, *_ = map(np.asarray, res)
                    ok = (
                        (pay[delay] == 1)
                        and (pay[places] == 0).all()
                        and not end.any()
                        and (move.sum(0) == 6 * F.DIR[a]).all()
                    )
                    cases.append(
                        dict(
                            serial=j,
                            ep=idx,
                            images=img,
                            past=seq,
                            plans=options,
                            move=move,
                            pay=pay,
                            end=end,
                            raw=reward[-1],
                            death=done[-1],
                            ok=ok,
                            n=n,
                            delay=delay,
                        )
                    )
        x = {k: np.stack([v[k] for v in cases]) for k in cases[0]}
        for k in ["images", "past", "pay", "move"]:
            z = x[k]
            eq = z == z[::4].repeat(4, 0)
            if k == "images":
                eq = eq.reshape(len(z), T + 1, -1).all(-1)
                if LATE:
                    eq[:, :25] = True
                else:
                    eq[np.arange(T + 1)[None] < x["delay"][:, None] + 15] = True
            x["ok"] &= eq.reshape(len(z), -1).all(1)
        x["ok"] = x["ok"].reshape(-1, 4).all(1).repeat(4)
        if i < 640:
            orig = load(f"education_{i:04}")
            np.testing.assert_array_equal(x["images"][:16, :16], orig["images"][:, :16])
        if LATE:
            previous = load(f"attempt_{i:04}")
            assert not previous["ok"].any()
            np.testing.assert_array_equal(x["images"][:, :27], previous["images"])
            log(i, "late", int(x["ok"].sum()))
        save(name, **x)
        if i % 64 == 0:
            log(i, int(x["ok"].sum()), round(time.monotonic() - tic, 2))


@torch.no_grad()
def encode(base=False):
    torch.cuda.set_per_process_memory_fraction(0.32)
    model, _, _ = world()
    tic = time.monotonic()
    for i in range(640 if LATE else 0, 640 if base else N, 8):
        name = f"baseline_code_{i:04}" if base else f"{DATA}_code_{i:04}"
        if exists(name):
            continue
        guard()
        x = load(f"{DATA}_{i:04}")
        if base:
            old = [load(f"education_{k:04d}") for k in (i, i + 4)]
            for field in ["past", "images", "pay", "move", "end"]:
                x[field] = np.concatenate([u[field][:, : T + int(field == "images")] for u in old])
            assert (x["ep"] == np.concatenate([u["ep"] for u in old])).all()
        d = replay.tape(x)
        p = model.perception.periphery(d["frames"])[0]
        z = []
        for j in range(0, 32, 4):
            part = {k: v[j : j + 4] for k, v in d.items()}
            u = replay.features(model, model.cfg, part, 739172 + i * 100 + j, False, limit=T, schedule=[T])
            u.pop("check")
            z.append(u)
        save(name, sensory=p.half().cpu().numpy(), **{k: np.concatenate([a[k] for a in z]) for k in z[0]})
        if i % 64 == 0:
            log(i, round(time.monotonic() - tic, 1))


if __name__ == "__main__":
    if "--encode" in sys.argv:
        encode()
        encode(True)
    else:
        engine()
