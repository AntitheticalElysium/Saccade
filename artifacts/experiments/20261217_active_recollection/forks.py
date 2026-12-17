"""Physical paired histories. These simulator edits and labels are for evaluation only."""

from .core import D, W, np, torch, log, time, guard, exists, save, sys, write, load, cat
import jax
import jax.numpy as jnp
from craftax.craftax_classic.constants import BlockType, Achievement

CUTS = (22, 62, 142)
H = CUTS[-1]
N = 256
DIR = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]], np.int32)


def commands(axis, side, order):
    left, right = (1, 2) if axis == 0 else (3, 4)
    c = (3 if axis == 0 else 1) + side
    a, b = (left, right) if order == 0 else (right, left)
    past = np.array([c, 5, a, a, b, b, b, b, a, a] + [0] * (H - 10), np.int32)
    choices = np.array([[m] * 4 + [5] for m in (left, right)], np.int32)
    return past, choices


def compile_sim(hidden=False):
    env, params, reset, _, image = D.RP.env_and_render()

    @jax.jit
    def trial(initkey, keys, forks, path, options, vec, side, tip, paid, stock=None):
        _, s = reset(initkey)
        u = s.player_position
        if hidden:
            xy = u + jnp.arange(7)[:, None] * side
            field = s.map.at[xy[:, 0], xy[:, 1]].set(BlockType.GRASS.value)
            s = s.replace(
                map=field,
                inventory=s.inventory.replace(wood=jnp.int32(paid == BlockType.WATER.value)),
                player_direction=jnp.int32(
                    jnp.where(side[0] == -1, 4, jnp.where(side[0] == 1, 3, jnp.where(side[1] == -1, 2, 1)))
                ),
            )
            if stock is not None:
                bag = s.inventory.replace(
                    wood=stock[0] - jnp.int32(paid == BlockType.TREE.value),
                    stone=stock[1] - jnp.int32(paid == BlockType.STONE.value),
                    coal=stock[2] - jnp.int32(paid == BlockType.COAL.value),
                    iron=stock[3] - jnp.int32(paid == BlockType.IRON.value),
                    wood_pickaxe=jnp.int32(1),
                    stone_pickaxe=jnp.int32(1),
                )
                s = s.replace(inventory=bag)
            u = u + 6 * side
        # The axis is randomly set per game. Only endpoints and the prior award are crossed.
        xy = u + jnp.arange(-4, 5)[:, None] * vec
        field = s.map.at[xy[:, 0], xy[:, 1]].set(BlockType.GRASS.value)
        field = field.at[tuple(u - 7 * side if hidden else u + side)].set(paid)
        field = field.at[tuple(u - 5 * vec)].set(tip[0])
        field = field.at[tuple(u + 5 * vec)].set(tip[1])
        s = s.replace(map=field)

        def step(s, x):
            k, a = x
            _, n, r, d, _ = env.step(k, s, a, params)
            return n, (s, n.player_position - s.player_position, r, d, n.achievements)

        last, (states, ds, r, d, ach) = jax.lax.scan(step, s, (keys, path))
        frames = jax.lax.map(image, states, batch_size=4)
        frames = jnp.concatenate([frames, image(last)[None]], 0)

        def probe(q, K):
            def option(ctrl):
                def run(keys):
                    def move(s, x):
                        _, n, r, d, _ = env.step(x[0], s, x[1], params)
                        return n, (r, d, n.player_position - s.player_position, n.achievements)

                    return jax.lax.scan(move, q, (keys, ctrl))[1]

                return jax.vmap(run)(K)

            return jax.vmap(option)(options)

        tests = jax.tree.map(lambda x, z: jnp.concatenate((x[np.array(CUTS[:-1])], z[None]), 0), states, last)
        returns = jax.vmap(probe)(tests, forks)
        return frames, ds, r, d, ach, *returns

    return trial


def collect(smoke):
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)["cfg"]
    eps = D.load_split(cfg)["dev"]
    order = np.random.default_rng(170922).permutation(len(eps))[:N]
    trial = compile_sim()
    tic = time.monotonic()
    for lo in range(0, 1 if smoke else N, 4):
        name = f"game_{lo:04}"
        if exists(name) and not smoke:
            continue
        guard()
        out = []
        for j in range(lo, lo + (1 if smoke else 4)):
            ep = order[j]
            root, _ = D.RP._slot_keys(eps[ep].shard, eps[ep].slot)
            axis, side, first = (j % 2, (j // 2) % 2, (j // 4) % 2)
            past, options = commands(axis, side, first)
            kr, kf = jax.random.split(jax.random.PRNGKey(41801 + int(ep)))
            ks = jax.random.split(kr, H)
            kf = jax.random.split(kf, len(CUTS) * 16 * 5).reshape(len(CUTS), 16, 5, 2)
            for bonus in (0, 1):
                for layout in (0, 1):
                    kinds = [BlockType.TREE.value, BlockType.WATER.value]
                    tip = np.array(kinds[layout:] + kinds[:layout], np.int32)
                    vals = trial(
                        root, ks, kf, past, options, DIR[options[1, 0]], DIR[past[0]], tip, kinds[bonus]
                    )
                    rgb, delta, pay, end, ach, r, d, steps, won = map(np.asarray, vals)
                    assert (
                        pay[1] == 1
                        and ach[1, [Achievement.COLLECT_WOOD.value, Achievement.COLLECT_DRINK.value][bonus]]
                    )
                    out.append(
                        dict(
                            ep=int(ep),
                            serial=j,
                            mode=bonus,
                            layout=layout,
                            axis=axis,
                            side=side,
                            first=first,
                            targets=tip,
                            past=past,
                            plans=options,
                            images=rgb,
                            move=delta,
                            pay=pay,
                            end=end,
                            earned=ach,
                            raw=r,
                            terminal=d,
                            steps=steps,
                            winner=won,
                        )
                    )
        result = {k: np.stack([o[k] for o in out]) for k in out[0]}
        if smoke:
            log(result["move"][0, :10], result["pay"][:, :3], result["raw"][:, :, 0, :, 4].mean(-1))
            log("late pixels", np.count_nonzero(result["images"][0, 10:] != result["images"][1, 10:]))
        else:
            save(name, **result)
        if lo % 16 == 0:
            log(lo, N, round(time.monotonic() - tic, 1))


def panel():
    rows = []
    for lo in range(0, N, 4):
        v = load(f"game_{lo:04}")
        images = v.pop("images")
        pairs = np.arange(len(images)) ^ 1
        pixels = np.any(images != images[pairs], axis=(-1, -2, -3))
        v["diff"] = pixels
        rows.append(v)
    d = cat(rows)
    alt = np.arange(N * 4) ^ 1
    assert (d["layout"] != d["layout"][alt]).all()
    alive = (d["terminal"].cumsum(-1) - d["terminal"]) == 0
    y = (d["raw"] * alive * 0.997 ** np.arange(5)).sum(-1).mean(-1)
    d["y"] = y
    report = {}
    equal = []
    for i, t in enumerate(CUTS):
        good = ~d["end"][:, :t].any(1) & ~d["end"][alt, :t].any(1)
        for k in ("move", "earned", "pay", "end"):
            a = d[k][:, :t]
            good &= (a == a[alt]).reshape(len(a), -1).all(1)
        same = ~d["diff"][:, 10 : t + 1].any(1)
        center = (d["move"][:, :t].sum(1) == 0).all(1)
        have = good & same & center
        visible = d["diff"][:, :10].any(1)
        equal.append(have)
        zero = d["layout"] == 0
        win = (y[:, i].max(1) - y[:, i].min(1)) > 0.2
        z = have & zero
        paired = z & win & win[alt] & (y[:, i].argmax(1) != y[alt, i].argmax(1))
        report[t] = dict(
            total=2 * N,
            physical=int((good & zero).sum()),
            same=int((same & zero).sum()),
            eligible=int(z.sum()),
            signal=int((visible & z).sum()),
            distinct=int(paired.sum()),
            games=int(len(np.unique(d["ep"][z]))),
            payout=y[have, i].mean(1).mean(),
            upper=y[have, i].max(1).mean(),
        )
        log(t, report[t])
    d["equal"] = np.stack(equal, 1)
    save("games", **d)
    write("games", report)


if __name__ == "__main__":
    if "--report" not in sys.argv:
        collect("--smoke" in sys.argv)
    if "--smoke" not in sys.argv:
        panel()
