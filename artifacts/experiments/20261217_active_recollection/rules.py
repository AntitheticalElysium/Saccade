"""Generate actual matched sensor experiences under two resource rules. Labels and edits belong only to the simulator."""

from .core import np, torch, D, S, W, RUN, save, write, log, exists, cat, time, sys, guard
from .sites import labels, offsets
import jax
import jax.numpy as jnp


def episode_info(role):
    cfg = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)["cfg"]
    eps = D.load_split(cfg)[role]
    table = labels(role)
    src, off = offsets(table, eps)
    with np.load(S.LABELS / f"s0_{role}_labels.npz") as f:
        v = f["s_body"][:, 2].astype(int)
    candidates = {}
    for i, ep in enumerate(eps):
        trace = v[src[i] : src[i] + ep.T + 1]
        times = np.where((np.diff(trace) == 1) & (trace[:-1] <= 7))[0]
        ok = []
        for now in times[1:]:
            earlier = times[times < now][-1]
            if now - earlier >= 9 and (trace[earlier + 1 : now + 1] == 9).any():
                ok.append([now, earlier])
        if ok:
            candidates[i] = ok
    return cfg, eps, table, src, off, v, candidates


def kernel():
    env, params, reset, _, render = D.RP.env_and_render()

    @jax.jit
    def begin(key):
        return reset(key)[1]

    @jax.jit
    def segment(initial, ks, commands, extra):
        def step(s, args):
            _, x, r, d, _ = env.step(args[0], s, args[1], params)
            inc = x.player_drink > s.player_drink
            x = x.replace(
                player_drink=jnp.where(
                    inc, jnp.minimum(9, s.player_drink + 1 + extra), x.player_drink
                ).astype(s.player_drink.dtype)
            )
            return x, (render(x), x.player_drink, r, d, x.player_position, x.player_direction)

        return jax.lax.scan(step, initial, (ks, commands))

    return begin, segment


def collect(role, test):
    cfg, eps, L, st, off, drinks, available = episode_info(role)
    begin, segment = kernel()
    tic = time.monotonic()
    ids = np.array(list(available))
    log("possible", role, len(ids))
    for group in range(0, 1 if test else len(ids), 8):
        dest = f"shift_{role}_{group:04}"
        if not test and exists(dest):
            continue
        guard()
        rows = []
        for i in ids[group : group + (2 if test else 8)]:
            ep = eps[i]
            ticks = available[i]
            length = max(q[0] for q in ticks) + 1
            root, random = D.RP._slot_keys(ep.shard, ep.slot)
            actions = D.episode_fields(ep)["actions_taken"].numpy().astype("i")
            a = np.pad(actions[:length], (0, 63))
            random = np.asarray(random)
            ks = np.vstack([random, np.repeat(random[-1][None], 64, 0)])

            def simulate(extra):
                state = begin(root)
                parts = []
                for start in range(0, length, 64):
                    state, v = segment(state, ks[start : start + 64], a[start : start + 64], extra)
                    parts.append(tuple(map(np.asarray, v)))
                return [np.concatenate(v)[:length] for v in zip(*parts)]

            rgb, b, reward, dead, position, direction = simulate(1)
            original, control, cr, cd, cp, cdir = simulate(0)
            obs = D.frames_of(ep, 0, length)
            assert abs(original.astype("i2") - obs[1:]).max() <= 1
            base = np.concatenate([obs[:1], original])
            actual = L["t_reward"][off[i] : off[i] + length]
            pos = L["s_pos"][st[i] + 1 : st[i] + 1 + length]
            w = drinks[st[i] : st[i] + length + 1]
            np.testing.assert_array_equal(control, w[1:])
            np.testing.assert_array_equal(cp, pos)
            np.testing.assert_allclose(cr, actual, atol=1.0e-6)
            b = np.r_[w[0], b]
            rgb = np.concatenate([base[:1], rgb])
            same = (np.abs(base.astype("i2") - rgb.astype("i2")) == 0).all((1, 2, 3))
            # No new fork rewards, state changes or exact pixel corrections are hidden from the analysis.
            options = []
            for t, h in ticks:
                if (
                    dead[:t].any()
                    or not np.array_equal(pos[: t + 1], position[: t + 1])
                    or not np.allclose(actual[:t], reward[:t], atol=1.0e-6)
                ):
                    continue
                changes = np.where(
                    (np.diff(w[: t + 1]) == 1) & (np.diff(b[: t + 1]) == 2) & (w[:t] == b[:t])
                )[0]
                if len(changes) == 0:
                    continue
                h = changes[-1]
                if b[t] != w[t] or b[t + 1] - b[t] != 2 or b[h + 1] - b[h] != 2 or b[h] != w[h]:
                    continue
                if not np.all(same[t - 8 : t + 1]):
                    continue
                if np.any((w[:h] != b[:h])):
                    n_prev = 2
                else:
                    n_prev = 1
                at = np.flatnonzero(~same[:t])
                if not len(at):
                    continue
                # Player direction read just before the interaction indexes the physical resource.
                from .forks import DIR

                def site(j):
                    return L["s_pos"][st[i] + j] + DIR[direction[j - 1]]

                other = bool(np.any(site(t) != site(h)))
                options.append((other, t, h, t - int(at[-1]), n_prev))
            if not options:
                continue
            other, t, h, gap, n_prev = sorted(options, key=lambda x: (not x[0], x[1]))[0]
            d = np.abs(rgb[: t + 1].astype("i2") - base[: t + 1].astype("i2"))
            exact = bool(d[t - 8 :].max() == 0)
            # Store frames for each version. A real episode is never modified in place.
            if not test:
                save(
                    f"shifted_{role}_{i:05}",
                    images=rgb[: t + 2],
                    base=base[: t + 2],
                    rewards=reward[: t + 1],
                    drink=b[: t + 2],
                    original=w[: t + 2],
                )
            rows.append(
                [i, t, h, w[t], gap, int(other), int(exact), n_prev, int((d > 1).any((1, 2, 3)).sum())]
            )
        if not test:
            save(dest, rows=np.asarray(rows, dtype=int).reshape(-1, 9))
        if group % 32 == 0:
            log(group, len(ids), len(rows), round(time.monotonic() - tic, 1))
    if test:
        return
    table = cat([dict(np.load(p)) for p in sorted(RUN.glob(f"shift_{role}_????.npz"))])["rows"]
    save("rule_" + role, rows=table)
    out = dict(
        census=len(ids),
        passed=len(table),
        different=int(table[:, 5].sum()),
        pixel_exact=int(table[:, 6].sum()),
        isolated=int((table[:, 7] == 1).sum()),
        timestamps=np.quantile(table[:, 1], [0, 0.5, 1]),
        delays=np.quantile(table[:, 4], [0, 0.5, 1]),
    )
    write("rule_" + role, out)
    log(out)


if __name__ == "__main__":
    for role in [s for s in sys.argv[1:] if not s.startswith("--")]:
        collect(role, "--test" in sys.argv)
