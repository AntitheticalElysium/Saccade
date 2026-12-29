"""Independent scale for real Craftax play. Never imported by the learner."""

import sys, json, time
import classic
from context import np, torch, ROOT, TR, save, HERE
from live_scores import estimate


def simulate(batches=16, n=16):
    start = time.monotonic()
    rp, jax, *_ = classic.simulator(n)
    jnp = jax.numpy
    sys.path.insert(0, str(ROOT / "d4_mamba_jepa"))
    from expert.ppo_expert import load_expert, ScannedRNN

    weights = ROOT / "d4_mamba_jepa/artifacts/expert/ppo_expert_v2.msgpack"
    env, params, *_ = rp.env_and_render()
    net, w, _ = load_expert(
        str(weights), obs_dim=int(env.observation_space(params).shape[0]), action_dim=17, layer_size=512
    )

    @jax.jit
    def play(reset, seq, ctrl, eps, forced):
        width = reset.shape[0]
        o, s = jax.vmap(env.reset, in_axes=(0, None))(reset, params)
        h = ScannedRNN.initialize_carry(width, 512)

        def step(c, x):
            h, state, obs, prev = c
            envkey, choice, force = x
            ka, kn, ku, _ = jax.random.split(choice, 4)
            h, logits, _ = net.apply(w, h, (obs[None], prev[None]))
            a = jnp.where(
                jax.random.uniform(ku, (width,)) < eps,
                jax.random.randint(kn, (width,), 0, 17),
                jax.random.categorical(ka, logits[0]),
            )
            a = jnp.where(force >= 0, force, a)
            inp, out, reward, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(envkey, state, a, params)
            return (h, out, inp, done), (
                a,
                reward,
                done,
                out.achievements,
                out.player_position - state.player_position,
            )

        _, ans = jax.lax.scan(step, (h, s, o, jnp.zeros(width, bool)), (seq, ctrl, forced))
        return ans

    def batch(reset, seq, ctrl, rate, forced=None):
        if forced is None:
            forced = np.full(seq.shape[:2], -1, dtype=np.int32)
        out = play(reset, seq, ctrl, jnp.array(rate, dtype=jnp.float32), jnp.asarray(forced, dtype=jnp.int32))
        r = {k: np.asarray(t).swapaxes(0, 1) for k, t in zip(("action", "reward", "done", "ach", "move"), out)}
        r["valid"] = np.concatenate(
            [np.ones((len(reset), 1), bool), np.cumsum(r["done"], 1)[:, :-1] == 0], axis=1
        )
        return r

    verified = 0
    table = {}
    for shard, rate in enumerate(rp.manifest()["epsilons"]):
        rs, command = rp.round_keys(shard)
        command = command[:96]
        seq = jax.vmap(lambda key: jax.random.split(jax.random.split(key, 4)[3], rp.NUM_ENVS))(command)
        result = batch(rs, seq, command, rate)
        count = 0
        for i in range(rp.NUM_ENVS):
            target = rp.episode_fields(shard, i)
            end = min(len(command), len(target["actions_taken"]))
            np.testing.assert_array_equal(target["actions_taken"][:end], result["action"][i, :end])
            np.testing.assert_allclose(target["rewards"][:end], result["reward"][i, :end], atol=1.0e-6)
            np.testing.assert_array_equal(target["terminated"][:end], result["done"][i, :end])
            count += end
        table[shard] = count
        verified += count
        print("recovered", shard, rate, count, flush=True)
    random = json.loads((HERE / f"classic_fixture_{n}.json").read_text())
    data = {}
    for b in range(batches):
        tape = classic.keys(jax, b, n)
        ctrl = jax.random.split(jax.random.PRNGKey(71823700 + b), classic.H)
        u = np.random.default_rng(709 + b).integers(17, size=(classic.H, n))
        check = classic.summarize(batch(tape[0], tape[1:], ctrl, 1.0, u))
        for k, v in check.items():
            np.testing.assert_allclose(random["random"][str(b)][k], v, atol=1.0e-6)
        for rate in [0.0, 0.10, 0.25]:
            vals = classic.summarize(batch(tape[0], tape[1:], ctrl, rate))
            data.setdefault(str(rate), []).append(vals)
        print("complete", b + 1, "of", batches, round(time.monotonic() - start, 2), flush=True)
    save(
        f"teacher_{batches * n}",
        dict(
            sha=TR.file_sha256(weights),
            slots=table,
            verified=verified,
            random=batches * n,
            batch=n,
            rows={k: {name: np.concatenate([x[name] for x in v]) for name in v[0]} for k, v in data.items()},
        ),
    )
    assert not torch.cuda.is_initialized()


def report(n):
    raw = json.loads((HERE / "teacher_256.json").read_text())
    assert n <= raw["random"] and n % 16 == 0
    ind = np.arange(n)
    result = dict(n=n)
    for key, rows in raw["rows"].items():
        stats = dict(zip(rows, estimate([np.asarray(y)[:n] for y in rows.values()], ind)))
        print(key, np.round(stats["reward"], 3))
        result[key] = stats
    save(f"teacher_summary_{n}", result)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        report(int(sys.argv[1]))
    else:
        simulate()
