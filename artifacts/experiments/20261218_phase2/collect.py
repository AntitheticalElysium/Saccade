"""Fresh lawful trajectories. Causal records, terminals before respawn. No treatment sees scoring masks."""

from pathlib import Path
import json
import hashlib
import time
import sys
from importlib import import_module
import numpy as np
import jax
import jax.numpy as jnp

S = import_module("artifacts.experiments.20261217_revision_design.replay")
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer  # noqa: E402

P, L, old, env = S.P, S.L, S.old, S.env
N = 24
T = 5000
B = 40
ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
RUN.mkdir(exist_ok=True)
image = make_craftax_pixel_renderer(7)


def observe(s):
    return jnp.clip(jnp.round(image(s)), 0, 255).astype(jnp.uint8)


def record(s):
    return dict(
        pos=s.player_position.astype(jnp.int16),
        packed=S.pack(s),
        light=s.light_level,
        sleeping=s.is_sleeping,
        heading=s.player_direction.astype(jnp.int8),
    )


def main(smoke):
    net, w, _ = P.load_expert(
        P.PARAMS, obs_dim=int(env.observation_space(L.standard()).shape[0]), action_dim=17, layer_size=P.LAYER
    )

    @jax.jit
    def run(start, orig, eps, params, keys):
        def step(c, x):
            h, s, o, first = c
            ka, kn, ku, sk = jax.random.split(x, 4)
            h, policy, _ = net.apply(w, h, (o[None], first[None]))
            a = jnp.where(
                jax.random.uniform(ku, (N,)) < eps,
                jax.random.randint(kn, (N,), 0, 17),
                jax.random.categorical(ka, policy[0]),
            )
            obs, z, r, _, _ = jax.vmap(env.step)(jax.random.split(sk, N), s, a, params)
            dead = jax.vmap(L.dead)(z)
            rs = jax.vmap(old.restart)(z, orig, orig.player_position)
            nxt = old.choose(dead, rs, z)
            newobs = jnp.where(dead[:, None], jax.vmap(env.get_obs)(nxt), obs)
            # The observer is never told a world coordinate. Test the sensors and boundaries here.
            ok = (s.player_position - z.player_position).__abs__().sum(-1) <= 1
            for field in (
                "map",
                "growing_plants_positions",
                "growing_plants_age",
                "growing_plants_mask",
                "timestep",
                "light_level",
            ):
                ok = ok & (getattr(nxt, field) == getattr(z, field)).reshape(N, -1).all(1)
            for field in ("mob_map", "zombies", "cows", "skeletons", "arrows", "arrow_directions", *L.PLAYER):
                for a1, a2 in zip(jax.tree.leaves(getattr(nxt, field)), jax.tree.leaves(getattr(orig, field))):
                    ok = ok & (~dead | (a1 == a2).reshape(N, -1).all(1))
            return (h, nxt, newobs, dead), (s, z, a, r, dead, ok)

        return jax.lax.scan(step, start, keys)

    @jax.jit
    def pack(s):
        return jax.vmap(observe)(s), jax.vmap(record)(s)

    tic = time.monotonic()
    seen = set()
    for g in range(9):
        path = RUN / f"batch{g}.json"
        if path.exists() and not smoke:
            seen.update(json.loads(path.read_text())["hashes"])
            continue
        key = jax.random.PRNGKey(21826010 + g)
        eps = np.repeat([0.1, 0.25, 0.5, 1.0], [13, 5, 3, 3]).astype("f")
        varied = (np.arange(N) + g) % 2
        gen = np.random.default_rng(21827010 + g)
        rules = [
            {k: int(gen.choice(old.R.GRID[k])) for k in ("water_drink", "cow_food", "plant_food")} if v else {}
            for v in varied
        ]
        params = L.stack(rules)
        obs, orig = jax.vmap(env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), params)
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in np.array(orig.map)]
        assert len(set(hashes)) == N and not seen.intersection(hashes)
        seen.update(hashes)
        h = P.ScannedRNN.initialize_carry(N, P.LAYER)
        state = (h, orig, obs, jnp.zeros(N, bool))
        keys = jax.random.split(jax.random.fold_in(key, 1), T)
        count = np.zeros(N, dtype=int)
        size = 320 if smoke else T
        room = size + (250 if not smoke else 100)
        pixels = np.lib.format.open_memmap(
            RUN / f"{'smoke' if smoke else 'rgb' + str(g)}.npy", "w+", np.uint8, (N, room, 63, 63, 3)
        )
        sdata = None
        reward = np.zeros((N, room), np.float32)
        cmd = np.zeros((N, room), np.int32)
        terminal = np.zeros((N, room), bool)
        first = np.zeros((N, room), bool)
        first[:, 0] = True
        a0 = np.zeros((N, room), int)
        for lo in range(0, size, B):
            state, (ss, z, actions, rewards, end, ok) = run(state, orig, eps, params, keys[lo : lo + B])
            assert np.asarray(ok).all()
            done = np.asarray(end)
            actions = np.asarray(actions)
            rewards = np.asarray(rewards)
            # Real pre-action frames, followed on terminal steps by a separate endpoint.
            is_last = lo + B == size
            close = done.copy()
            if is_last:
                close[-1, :] = True
            idx, j = np.where(close)
            # Render in small fixed groups. Every terminal uses z, never a respawn.
            steps = np.stack(
                [np.arange(B)[:, None].repeat(N, 1), np.arange(N)[None, :].repeat(B, 0)], -1
            ).reshape(-1, 2)
            x, y = steps.T
            partial = np.r_[x, idx]
            lane = np.r_[y, j]
            before = np.vstack([np.zeros((1, N), int), done.cumsum(0)[:-1]])
            dst = count[lane] + partial + before[partial, lane] + (np.arange(len(lane)) >= B * N)
            assert dst.max() < room
            if sdata is None:
                sample = jax.tree.map(np.asarray, jax.vmap(record)(orig))
                sdata = {k: np.empty((N, room, *v.shape[1:]), v.dtype) for k, v in sample.items()}

            # Stack the endpoints after the dense portion.

            # Keep the varying number of endpoints out of JIT shapes.
            ee = (len(idx) + 191) // 192 * 192
            if ee:
                ix = np.resize(idx, ee)
                jx = np.resize(j, ee)
                extra = jax.tree.map(lambda q: q[ix, jx], z)
            for pos in range(0, len(dst), 192):
                n = min(len(dst) - pos, 192)
                if pos < B * N:
                    packet = jax.tree.map(lambda q: q.reshape(B * N, *q.shape[2:])[pos : pos + 192], ss)
                else:
                    base = pos - B * N
                    packet = jax.tree.map(lambda q: q[base : base + 192], extra)
                frame, info = pack(packet)
                loc = lane[pos : pos + n], dst[pos : pos + n]
                pixels[loc] = np.array(frame)[:n]
                for k, v in info.items():
                    sdata[k][loc] = np.asarray(v)[:n]
                if pos == 0 and lo == 0:
                    single = jax.tree.map(lambda q: q[0], packet)
                    check = np.asarray(jax.jit(observe)(single))
                    assert np.abs(check.astype(int) - np.asarray(frame[0])).max() <= 1
            cur = dst[: B * N].reshape(B, N)
            js = np.arange(N)[None, :]
            cmd[js, cur] = actions
            reward[js, cur + 1] = rewards
            terminal[js, cur + 1] = done
            first[j[done[idx, j]], cur[idx, j][done[idx, j]] + 2] = True
            a0[js, cur] = lo + np.arange(B)[:, None]
            for k in range(N):
                count[k] += B + close[:, k].sum()
            if lo == 0 or (lo + B) % 1000 == 0:
                print(g, lo + B, int(terminal.sum()), round(time.monotonic() - tic, 1), flush=True)
        lengths = count
        assert terminal.sum() == lengths.sum() - N * (size + 1) + (terminal[np.arange(N), lengths - 1]).sum()
        end = np.arange(room)[None, :] == lengths[:, None] - 1
        valid = np.arange(room)[None, :] < lengths[:, None]
        first &= valid
        for j in range(N):
            k = lengths[j]
            assert np.array_equal(first[j, 1:k], terminal[j, : k - 1])
            assert (np.abs(np.diff(sdata["pos"][j, :k], axis=0)).sum(1)[~first[j, 1:k]] <= 1).all()
        delta = np.diff(sdata["pos"], axis=1, prepend=sdata["pos"][:, :1])
        delta[first] = 0
        # Verified anchor, unknown offset. Never supply the offset for an unverified life.
        offset = first & (sdata["pos"] != sdata["pos"][:, :1]).any(-1)
        rel = np.zeros_like(sdata["pos"])
        anchor = np.zeros((N, room), bool)
        for j in range(N):
            starts = np.where(first[j])[0]
            for u, v in zip(starts, np.r_[starts[1:], lengths[j]]):
                rel[j, u:v] = delta[j, u:v].cumsum(0)
                anchor[j, u:v] = not offset[j, u]
                assert np.all(rel[j, u:v] == sdata["pos"][j, u:v] - sdata["pos"][j, u])
        pixels.flush()
        del pixels
        report = dict(
            g=g,
            hashes=hashes,
            steps=int(size * N),
            ends=int(terminal.sum()),
            offsets=int(offset.sum()),
            lengths=lengths.tolist(),
            eps=eps.tolist(),
            varied=varied.tolist(),
            rules=rules,
        )
        print("finished", g, report["ends"], report["offsets"], round(time.monotonic() - tic, 1), flush=True)
        if smoke:
            return
        np.savez_compressed(
            RUN / f"meta{g}.npz",
            **sdata,
            eps=eps,
            variant=varied,
            world=np.arange(N) + g * N,
            length=lengths,
            valid=valid,
            first=first,
            done=terminal,
            life=first.cumsum(1),
            act=cmd,
            reward=reward,
            delta=delta,
            position=rel,
            anchor=anchor,
            final=end,
        )
        path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main("--smoke" in sys.argv)
