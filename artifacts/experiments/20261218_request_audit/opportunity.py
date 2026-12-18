"""Replay source tapes and count direct downstream demands of prior cross-life information."""

from importlib import import_module
import json
import sys
import numpy as np
import jax
import jax.numpy as jnp
from render import C, D, ROOT, N, OUT

U = import_module("artifacts.experiments.20261217_memory_design_review.audit")
L = C.L
A = U.ACTIONS


@jax.jit
def gather(s, initial, params, keys, actions):
    def step(s, inputs):
        key, a = inputs
        _, sn, r, _, _ = jax.vmap(C.env.step)(key, s, a, params)
        dead = jax.vmap(L.dead)(sn)
        info = jax.vmap(C.old.fields)(s, a, sn, jnp.zeros_like(C.old.stale(s)))
        obs = {k: info[k] for k in ["drink", "cow", "plant", "d", "f", "face", "food", "raw", "pos"]}
        after = C.old.choose(dead, jax.vmap(C.old.restart)(sn, initial, initial.player_position), sn)
        return after, (s, dict(**obs, dead=dead, r=r))

    return jax.lax.scan(step, s, (keys, actions))


@jax.jit
def branch(start, par, k, a, override):
    def step(s, incoming):
        keys, act, i = incoming
        use = jax.tree.map(lambda p, q: jnp.where(i == 0, q, p), par, override)
        _, sn, r, _, _ = jax.vmap(C.env.step)(keys, s, act, use)
        return sn, dict(food=sn.player_food, water=sn.player_drink, r=r, dead=jax.vmap(L.dead)(sn))

    return jax.lax.scan(step, start, (k, a, jnp.arange(len(k))))[1]


def replay(g):
    z = dict(np.load(D.DATA / f"meta{g}.npz"))
    rules = json.loads((D.DATA / f"batch{g}.json").read_text())["rules"]
    params = L.stack(rules)
    key = jax.random.PRNGKey(21826010 + g)
    _, initial = jax.vmap(C.env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)
    ks = jax.random.split(jax.random.fold_in(key, 1), 5000)
    keys = jax.vmap(lambda a: jax.random.split(jax.random.split(a, 4)[3], N))(ks)
    mask = z["valid"] & ~z["done"] & ~z["final"]
    x, y = np.where(mask)
    action = z["act"][mask].reshape(N, 5000).T
    s = initial
    held = []
    ledger = []
    rows = []
    for i in range(0, 5000, 100):
        s, (states, info) = gather(s, initial, params, keys[i : i + 100], action[i : i + 100])
        d = jax.tree.map(np.asarray, info)
        t, col = np.where(
            (d["drink"] | d["plant"] | d["cow"]) & ~d["dead"] & z["variant"].astype(bool)[None, :]
        )
        if len(t):
            held.append(jax.tree.map(lambda a: np.asarray(a)[t, col], states))
            ledger.extend(zip(t + i, col))
        rows.append(d)
    data = {k: np.concatenate([e[k] for e in rows]) for k in rows[0]}
    np.testing.assert_array_equal(z["pos"][mask].reshape(N, 5000, 2).swapaxes(0, 1), data["pos"])
    np.testing.assert_array_equal(z["done"][x, y + 1].reshape(N, 5000).T, data["dead"])
    np.testing.assert_allclose(z["reward"][x, y + 1].reshape(N, 5000).T, data["r"], atol=1e-6)
    ix = {u: i for i, u in enumerate(ledger)}
    states = jax.tree.map(lambda *a: np.concatenate(a), *held)
    all_events = {}
    will = []
    args = []
    for name, (prior, delta, law, options) in A.items():
        opts = np.array(options)
        lives = U.life(data)
        all_events[name] = int((data[name] & ~data["dead"] & z["variant"].astype(bool)[None, :]).sum())
        for col in np.where(z["variant"])[0]:
            life = -1
            seen = []
            for t in np.where(data[name][:, col] & ~data["dead"][:, col])[0]:
                if life != lives[t, col]:
                    own = np.ones(len(opts), bool)
                    life = lives[t, col]
                pos = data["face"][t, col]
                space = 9 - int(data[prior][t, col])
                actual = int(data[delta][t, col])
                v = np.minimum(space, opts)
                assert min(space, rules[col][law]) == actual, (t, col, name, space, actual, rules[col][law])
                match = v == actual
                diff = [k for k, j, loc in seen if j < life and (loc != pos).any()]
                if diff and np.ptp(v[own]) > 0:
                    choice = opts[np.argmax(np.where(own, np.abs(v - actual), -1))]
                    assert min(space, choice) != actual
                    args.append((ix[t, col], t, col, {**rules[col], law: int(choice)}))
                    will.append(
                        dict(
                            world=int(g * N + col),
                            action_index=int(t),
                            tag=name,
                            source=int(diff[-1]),
                            gap=int(t - diff[-1]),
                            law=int(rules[col][law]),
                            alt=int(choice),
                        )
                    )
                if match.sum() == 1:
                    seen.append((t, life, pos.copy()))
                own &= match
    for base in range(0, len(args), 96):
        sub = args[base : base + 96]
        n = len(sub)
        pack = sub + [sub[-1]] * (96 - n)
        ind, t, col, alt = zip(*pack)
        tt = np.arange(128 if "--long" in sys.argv else 8)[:, None] + np.asarray(t)
        lane = np.asarray(col)
        frame = np.minimum(4999, tt)
        start = jax.tree.map(lambda a: a[list(ind)], states)
        par = jax.tree.map(lambda a: a[lane], params)

        def fork(override):
            return jax.tree.map(
                np.asarray, branch(start, par, keys[frame, lane], action[frame, lane], override)
            )

        real = fork(par)
        other = fork(L.stack(alt))
        ok = (tt < 5000) & (
            np.vstack([np.zeros(96), np.cumsum(real["dead"] | other["dead"], axis=0)[:-1]]) == 0
        )
        np.testing.assert_allclose(real["r"][ok], data["r"][frame, lane][ok], atol=1e-6)
        assert np.all((real["food"][0] != other["food"][0]) | (real["water"][0] != other["water"][0]))
        dr = (abs(real["r"] - other["r"]) > 1.0e-6) & ok
        dc = (real["dead"] != other["dead"]) & ok
        for j in range(n):
            will[base + j].update(
                reward1=int(dr[0, j]),
                reward8=int(dr[:8, j].any()),
                cont1=int(dc[0, j]),
                cont8=int(dc[:8, j].any()),
                horizon=int(ok[:8, j].sum()),
                **(
                    {f"reward{t}": int(dr[:t, j].any()) for t in [16, 32, 64, 128]}
                    if "--long" in sys.argv
                    else {}
                ),
                **(
                    {f"cont{t}": int(dc[:t, j].any()) for t in [16, 32, 64, 128]}
                    if "--long" in sys.argv
                    else {}
                ),
                **({"seen": int(ok[:, j].sum())} if "--long" in sys.argv else {}),
            )
    return dict(events=all_events, strict=will)


def main():
    results = {}
    for g in [9, 10, 11, 12, 0, 1, 2, 3]:
        path = OUT / (f"long{g}.json" if "--long" in sys.argv else f"support{g}.json")
        if not path.exists():
            packet = replay(g)
            path.write_text(json.dumps(packet))
        packet = json.loads(path.read_text())
        print(g, packet["events"], len(packet["strict"]), flush=True)
        results[g] = packet
    out = {}
    for name, groups in [("fit", range(4)), ("test", range(9, 13))]:
        out[name] = {}
        for tag in A:
            rows = [row for g in groups for row in results[g]["strict"] if row["tag"] == tag]
            out[name][tag] = dict(
                total=sum(results[g]["events"][tag] for g in groups),
                strict=len(rows),
                worlds=len(set(row["world"] for row in rows)),
                gap=float(np.median([row["gap"] for row in rows])) if rows else None,
                **{k: sum(row[k] for row in rows) for k in ["reward1", "reward8", "cont1", "cont8"]},
                full=sum(row["horizon"] == 8 for row in rows),
            )
    if "--long" in sys.argv:
        before = json.loads((ROOT / "laws.json").read_text())
        assert before["summary"] == out
        for g in results:
            for actual, original in zip(results[g]["strict"], before["batches"][str(g)]["strict"]):
                assert all(actual[k] == v for k, v in original.items())
        for name, groups in [("fit", range(4)), ("test", range(9, 13))]:
            for tag in A:
                rows = [row for g in groups for row in results[g]["strict"] if row["tag"] == tag]
                out[name][tag]["delayed"] = {
                    t: [
                        sum(r[f"reward{t}"] for r in rows),
                        sum(r[f"cont{t}"] for r in rows),
                        sum(r["seen"] >= t for r in rows),
                    ]
                    for t in [16, 32, 64, 128]
                }
    print(out)
    (ROOT / ("delayed.json" if "--long" in sys.argv else "laws.json")).write_text(
        json.dumps(dict(summary=out, batches=results), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
