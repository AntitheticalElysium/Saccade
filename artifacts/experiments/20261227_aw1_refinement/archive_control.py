"""Run the previously scored reset panel with precisely the two old environment tapes."""

import sys, json, time
import classic, stage, panel
from context import torch, np, TR, D, HERE, DIR, save
from play import Player, Sight
from live_scores import estimate

OLD = HERE.parent / "20261220_aw1_campaign"
HORIZON = 256
TOTAL = 320
BATCH = 16
US = ("packed", "split")
CONTROLS = ("older", "revise")


def recorded():
    with np.load(HERE.parent / "20261217_memory_in_action/run/policy.npz") as z:
        a = dict(
            rows=z["ep"],
            action=z["reference_act"],
            reward=z["reference_reward"],
            done=z["reference_death"],
            ach=z["reference_ach"],
        )
    items = []
    for j in range(0, TOTAL, 32):
        with np.load(OLD / "run/games_motors_revise" / f"block{j:04d}.npz") as z:
            items.append({k: z[k] for k in a})
    b = {k: np.concatenate([v[k] for v in items]) for k in a}
    assert len(np.unique(b["rows"])) == TOTAL
    np.testing.assert_array_equal(a["rows"], b["rows"])
    return dict(older=a, revise=b)


def keys(sim, slots):
    rp, jax, *_ = sim
    eps = [e for e in D.load_split(stage.config())["dev"] if not e.world]
    assert len(eps) == 1009

    def key(shard, slot):
        source = jax.random.PRNGKey(rp.SUPPORT_SEED + shard)
        r = jax.random.split(source)[1]
        return jax.random.split(r, rp.NUM_ENVS)[slot]

    true = [eps[j] for j in slots]
    k = jax.vmap(key)(np.array([x.shard for x in true]), np.array([x.slot for x in true]))
    for j in (0, 16, 177, 319):
        e = true[j]
        np.testing.assert_array_equal(k[j], rp._slot_keys(e.shard, e.slot)[0])
    tapes = {}
    for role, group, seed in [("older", 16, 219011), ("revise", 32, 77313)]:
        tapes[role] = jax.numpy.concatenate(
            [
                jax.random.split(jax.random.PRNGKey(seed + j), group * HORIZON).reshape(HORIZON, group, 2)
                for j in range(0, TOTAL, group)
            ],
            axis=1,
        )
    return k, tapes


def records(q):
    reward = q["reward"]
    done = q["done"].astype(bool)
    keep = np.concatenate([np.ones((len(done), 1), bool), np.cumsum(done[:, :-1], axis=1) == 0], axis=1)
    r = reward * keep
    if "valid" in q:
        np.testing.assert_array_equal(q["valid"], keep)
    return keep, dict(
        raw=r.sum(1, dtype=float),
        discounted=(r * 0.997 ** np.arange(HORIZON)).sum(1),
        survival=keep.sum(1),
        alive=keep[:, -1] & ~done[:, -1],
        objectives=(q["ach"].astype(bool) & keep[..., None]).any(1).sum(1),
    )


def make_checker(sim):
    rp, jax, *_ = sim
    import jax.numpy as jnp
    from craftax.craftax_classic.game_logic import is_near_block, BlockType

    env, par, reset, _, _ = rp.env_and_render()

    def rollout(seed, steps, actions):
        initial = reset(seed)[1]

        def advance(s, item):
            k, a = item
            _, nxt, r, d, _ = env.step(k, s, a, par)
            near = is_near_block(s, BlockType.CRAFTING_TABLE.value)
            return nxt, (
                r,
                d,
                nxt.achievements,
                s.achievements,
                near,
                s.inventory.wood,
                s.inventory.stone,
                s.is_sleeping,
            )

        return jax.lax.scan(advance, initial, (steps, actions))[1]

    exe = jax.jit(jax.vmap(rollout, in_axes=(0, 1, 0)))

    def read(q, begin, tape):
        act = q["action"]
        keep, metrics = records(q)
        parts = []
        assert len(act) == len(begin) == tape.shape[1] and len(act) % BATCH == 0
        for j in range(0, len(act), BATCH):
            a = slice(j, j + BATCH)
            trace = exe(begin[a], tape[:, a], jnp.asarray(act[a], dtype=jnp.int32))
            parts.append([np.asarray(x) for x in trace])
        reward, death, ach, before, table, wood, stone, sleep = [np.concatenate(xs) for xs in zip(*parts)]
        np.testing.assert_allclose(reward[keep], q["reward"][keep], atol=1e-6)
        np.testing.assert_array_equal(death[keep], q["done"][keep])
        np.testing.assert_array_equal(ach[keep], q["ach"][keep])
        for typ, command, slot in [("wood", 11, 5), ("stone", 12, 13)]:
            material = (wood >= 1) & ((stone >= 1) if command == 12 else True)
            window = keep & ~before[:, :, slot]
            ok = window & table & material & ~sleep
            tried = window & (act == command)
            made = window & ach[:, :, slot]
            np.testing.assert_array_equal(tried & ok, made)
            extra = dict(
                able=ok.any(1),
                achieved=made.any(1),
                attempts=tried.sum(1),
                no_table=(tried & ~table).sum(1),
                missing_resources=(tried & ~material).sum(1),
                immediate=(made & (ok.cumsum(1) == 1)).any(1),
            )
            metrics.update({typ + "_" + k: v for k, v in extra.items()})
        return metrics

    return read


def restore():
    raw = recorded()
    sim = classic.simulator(BATCH)
    begin, tapes = keys(sim, raw["older"]["rows"])
    check = make_checker(sim)
    ans = {}
    with np.load(OLD / "mechanics_extended.npz") as earlier:
        for name, q in raw.items():
            out = check(q, begin, tapes[name])
            np.testing.assert_array_equal(earlier["episode"], q["rows"])
            for key, v in out.items():
                if key.startswith(("wood", "stone")):
                    np.testing.assert_array_equal(earlier[name + "_" + key], v)
            ans[name] = out
            print(
                name,
                round(out["raw"].mean(), 5),
                round(out["discounted"].mean(), 5),
                out["wood_able"].sum(),
                out["wood_achieved"].sum(),
                flush=True,
            )
    for role, ref in [("older", "archive"), ("revise", "motor")]:
        prior = json.loads((OLD / f"{ref}_games.json").read_text())["values"][role]
        for new, old in [("raw", "undiscounted"), ("discounted", "discounted")]:
            assert abs(ans[role][new].mean() - prior[old]["estimate"][0]) < 1.0e-6
    assert not torch.cuda.is_initialized()
    save("archived_controls", ans)


@torch.no_grad()
def evaluate(tag):
    assert (HERE / "archived_controls.json").exists()
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.85)
    cfg, m, nets, ck = panel.read(tag)
    assert ck["fixation_controller"]["served_version"] == 0
    directory = DIR / tag / "historical"
    directory.mkdir(exist_ok=True)
    stamp = TR.file_sha256(DIR / tag / "actors.pt")
    sim = classic.simulator(BATCH)
    archived = recorded()
    begin, tapes = keys(sim, archived["older"]["rows"])
    tic = time.monotonic()
    for j in range(0, TOTAL, BATCH):
        a = slice(j, j + BATCH)
        for name, tape in tapes.items():
            for policy in US:
                file = directory / f"{name}_{policy}_{j}.npz"
                if file.exists():
                    with np.load(file) as v:
                        assert str(v["hash"]) == stamp
                    continue
                gaze = Sight(m, ck, "predictive")
                agent = Player(m, cfg, nets[policy], gaze, BATCH, HORIZON, seed=93020 + j // BATCH, entries=8192)
                result = classic.trial(sim, begin[a], tape[:, a], controller=agent, verify=j == 0)
                with file.with_suffix(".tmp").open("wb") as f:
                    np.savez_compressed(f, **result, rows=archived[name]["rows"][a], hash=stamp)
                file.with_suffix(".tmp").replace(file)
                print(tag, j, name, policy, round(time.monotonic() - tic, 1), flush=True)
                del agent, gaze


def audit(tag):
    sim = classic.simulator(BATCH)
    checker = make_checker(sim)
    archive = recorded()
    initial, tapes = keys(sim, archive["older"]["rows"])
    folder = DIR / tag / "historical"
    rows = {}
    stamp = TR.file_sha256(DIR / tag / "actors.pt")
    for name, tape in tapes.items():
        data = rows[name] = {}
        for actor in US:
            parts = []
            for i in range(0, TOTAL, BATCH):
                with np.load(folder / f"{name}_{actor}_{i}.npz") as z:
                    assert str(z["hash"]) == stamp
                    parts.append({k: z[k] for k in ("action", "reward", "done", "ach", "valid", "rows")})
            material = {k: np.concatenate([w[k] for w in parts]) for k in parts[0]}
            np.testing.assert_array_equal(material["rows"], archive[name]["rows"])
            data[actor] = checker(material, initial, tape)
    save(tag + "_historical_games", rows)
    assert not torch.cuda.is_initialized()


def aggregate(tags):
    base = json.loads((HERE / "archived_controls.json").read_text())
    runs = [json.loads((HERE / f"{tag}_historical_games.json").read_text()) for tag in tags]
    panel = {}

    def means(d):
        a = dict(zip(d, estimate(list(d.values()), np.arange(TOTAL))))
        for typ in ["wood", "stone"]:
            opportunities = sum(d[typ + "_able"])
            hits = sum(d[typ + "_achieved"])
            a[typ + "_pooled"] = [opportunities * len(runs), hits * len(runs), hits / max(1, opportunities)]
        return a

    for name, ref in base.items():
        obs = panel[name] = {}
        before = {k: np.array(t, float) for k, t in ref.items()}
        obs["baseline"] = means(before)
        for policy in US:
            current = {k: np.mean([q[name][policy][k] for q in runs], 0) for k in before}
            delta = {k: current[k] - before[k] for k in current}
            obs[policy] = means(current)
            obs[policy + "_change"] = dict(zip(delta, estimate(list(delta.values()), np.arange(TOTAL))))
            print(
                name,
                policy,
                "score",
                np.round(obs[policy]["discounted"], 3),
                "change",
                np.round(obs[policy + "_change"]["discounted"], 3),
                "wood",
                obs[policy]["wood_pooled"],
                "stone",
                obs[policy]["stone_pooled"],
            )
    key = tags[0] if len(tags) == 1 else "pooled"
    save(key + "_history", dict(agents=tags, comparison=panel))


if __name__ == "__main__":
    m = sys.argv[1]
    if m == "restore":
        restore()
    elif m == "live":
        evaluate(sys.argv[2])
    elif m == "audit":
        audit(sys.argv[2])
    elif m == "aggregate":
        aggregate(sys.argv[2].split(","))
    else:
        raise ValueError(m)
