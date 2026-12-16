"""Unseen motor proposals sampled from lived, uninterrupted command sequences. Real game outcomes, paired by offer."""

from .core import OLD, RUN, log, torch, np, sys, D, save, write, time, restore, P
from importlib import import_module
import jax
from functools import lru_cache

E = import_module(P + ".panels")


@lru_cache()
def vocabulary(length, exclude):
    eps, z, s, off = E.labels(False)
    games = np.unique(OLD.data("train_panel")["rows"][:, 0])
    physical = (
        torch.load(OLD.PAST / "effect16201.pt", map_location="cpu", weights_only=True)["emp"].numpy().any(-1)
    )
    action = z["t_action"]
    ex = np.load(OLD.S.LABELS / "s0_train_labels.npz")["t_exogenous"]
    seen = E.CTRL
    final = np.unique(seen[:, -1])
    assert len(final) == 1
    bank = []
    for e in games:
        u = slice(off[e], off[e] + eps[e].T)
        a = np.lib.stride_tricks.sliding_window_view(action[u], length)
        paid = ~np.lib.stride_tricks.sliding_window_view(ex[u], length).astype(bool).any(1)
        bank.append(a[paid & physical[a[:, :-1]].all(1) & (a[:, -1] == final[0])])
    keys, cnt = np.unique(np.concatenate(bank), axis=0, return_counts=True)
    if exclude and length == 5:
        valid = ~(keys[:, None] == seen[None]).all(2).any(1)
        keys, cnt = keys[valid], cnt[valid]
    log("catalogue", len(keys), cnt.sum(), length, exclude)
    return keys.astype(int), cnt / cnt.sum()


def build(role, length, reject=True):
    tag = f"{role}{length}"
    if (RUN / (tag + "_plans.npz")).exists():
        return restore(tag + "_plans")
    rnd = np.random.default_rng(dict(train=17307, dev=16108, valid=11990)[role] + length)
    roots = OLD.data(role + "_panel")["rows"]
    chosen = np.where((roots[:, 2] == 0) | (role == "train"))[0]
    library, freq = vocabulary(length, reject)
    # If using varied training, partition the catalogue by string, without DEV leakage.
    plans = library[np.stack([rnd.choice(len(freq), size=8, replace=False, p=freq) for _ in chosen])]
    if length == 5 and reject:
        assert not (plans[:, :, None] == E.CTRL).all(-1).any()
    info = dict(rows=roots[chosen], index=chosen, plans=plans)
    save(tag + "_plans", **info)
    return info


def collect(role, length, tag=None):
    panel = build(role, length) if tag is None else restore(role + tag + "_plans")
    label = str(length) if tag is None else tag

    p = panel["rows"]
    actions = panel["plans"]
    eps, z, src, off = E.labels(role == "dev")
    R = D.RP
    env, params, _, _, _ = R.env_and_render()
    count = dict(dev=16, train=2, valid=8)[role]
    seed = (
        dict(train=413215, valid=600714, dev=713808)[role] + length * 100000 + (0 if tag is None else 3000000)
    )

    @jax.jit
    def root(rk, keys, a, times):
        s = env.reset(rk, params)[1]

        def step(st, item):
            _, n, r, end, _ = env.step(item[0], st, item[1], params)
            return n, (st, n.player_position, r, end)

        _, (states, nt, rewards, dead) = jax.lax.scan(step, s, (keys, a))
        return jax.tree.map(lambda x: x[times], states), nt[times], rewards[times], dead[times]

    @jax.jit
    def roll(st, actions, keys):
        def process(plan):
            def trial(ks):
                def step(s, pair):
                    _, n, r, end, _ = env.step(pair[0], s, pair[1], params)
                    return n, (n.player_position - s.player_position, r, end)

                return jax.lax.scan(step, st, (ks, plan))[1]

            return jax.vmap(trial)(keys)

        return jax.vmap(process)(actions)

    ids = np.unique(p[:, 0])
    tic = time.monotonic()
    for b in range(0, len(ids), 32):
        key = f"engine_{role}{label}_{b:04d}"
        if (RUN / (key + ".npz")).exists():
            continue
        rows = []
        for e in ids[b : b + 32]:
            g = eps[e]
            idx = np.flatnonzero(p[:, 0] == e)
            ts = p[idx, 1]
            a = D.episode_fields(g)["actions_taken"].numpy()
            cmd = np.zeros(256, np.int32)
            cmd[: min(len(a), 256)] = a[:256]
            rk, keys = R._slot_keys(g.shard, g.slot)
            take = np.zeros(12, np.int32)
            take[: len(ts)] = ts
            state, nt, re, dead = root(rk, keys[:256], cmd, take)
            np.testing.assert_array_equal(state.player_position[: len(ts)], z["s_pos"][src[e] + ts])
            np.testing.assert_array_equal(nt[: len(ts)], z["s_pos"][src[e] + ts + 1])
            np.testing.assert_allclose(re[: len(ts)], z["t_reward"][off[e] + ts], atol=1e-6)
            np.testing.assert_array_equal(dead[: len(ts)], z["t_terminated"][off[e] + ts])
            for j, i in enumerate(idx):
                s = jax.tree.map(lambda x: x[j], state)
                k = jax.random.split(jax.random.PRNGKey(seed + int(i)), count * length).reshape(
                    count, length, 2
                )
                rows.append((i, *map(np.asarray, roll(s, actions[i].astype("i"), k))))
        save(key, **{k: np.stack(v) for k, v in zip(("id", "delta", "reward", "end"), zip(*rows))})
        if b % 128 == 0:
            log(role, length, b, len(ids), round(time.monotonic() - tic, 1))
    write(
        f"panel_{role}{label}",
        dict(
            games=len(ids),
            starts=len(p),
            tapes=count,
            distinct=len(np.unique(actions.reshape(-1, length), axis=0)),
        ),
    )


if __name__ == "__main__":
    for part in sys.argv[1:]:
        collect(part[:-1], int(part[-1]))
