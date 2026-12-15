"""Unmodified Craftax Classic common-noise forks. No game state enters the world."""

from pathlib import Path
import json
import time
import numpy as np
import torch
import jax
import jax.numpy as jnp
from saccade import data as D, train as T
from craftax.craftax_classic.constants import BlockType, Action

RP = D.RP
HOME = Path(__file__).resolve().parent
OUT = HOME / "run"


def main():
    torch.set_num_threads(1)
    _, _, _, step, render = RP.env_and_render()
    actions = np.array(
        [
            Action.NOOP.value,
            Action.LEFT.value,
            Action.RIGHT.value,
            Action.UP.value,
            Action.DOWN.value,
            Action.DO.value,
        ],
        np.int32,
    )

    @jax.jit
    def run(state, keys, acts):
        def tick(s, akey):
            k, a = akey
            _, n, r, end, _ = step(k, s, a)
            terrain = jax.lax.dynamic_slice(
                jnp.pad(n.map, 4, constant_values=BlockType.OUT_OF_BOUNDS.value),
                (n.player_position[0] + 1, n.player_position[1]),
                (7, 9),
            )
            return n, (n.player_position, render(n), r, end, terrain.reshape(-1))

        return jax.lax.scan(tick, state, (keys, acts))[1]

    cfg = T.load_cfg()
    eps = D.load_split(cfg)["dev"]
    prior = HOME.parent
    exclude = {r["ep"] for r in json.load(open(prior / "20261212_shared_dream_motion/run/screen_roots.json"))}
    for spec in json.load(open(prior / "20261211_orthogonal_place/run/panels.json"))["panels"].values():
        exclude.update(r["key"] for r in spec["items"])
    with np.load(T.ROOT / cfg["memory"]["sensor"] / "s0_dev_labels.npz") as f:
        shard, slot, lengths, xy, tiles, sleep, light = [
            f[k] for k in ("ep_shard", "ep_slot", "ep_T", "s_pos", "s_view", "s_sleep", "s_light")
        ]
    offsets = dict(zip(zip(shard, slot), np.r_[0, np.cumsum(lengths + 1)[:-1]]))
    rng = np.random.default_rng(151228)
    data = {}
    rows = []
    fail = []
    start = time.monotonic()
    used = set(exclude)
    for group, n in [("ordinary", 128), ("interaction", 64)]:
        good = 0
        for j in rng.permutation(len(eps)):
            ep = eps[int(j)]
            if ep.key in used or ep.T < 52:
                continue
            base = offsets[ep.shard, ep.slot]
            ts = np.arange(40, ep.T - 3)
            fields = D.episode_fields(ep)
            acts = fields["actions_taken"].int().numpy()
            candidates = ~sleep[base + ts]
            if group == "interaction":
                candidates &= (
                    (acts[ts] == Action.DO.value)
                    & (tiles[base + ts] != tiles[base + ts + 1]).any((1, 2))
                    & (xy[base + ts] == xy[base + ts + 1]).all(-1)
                )
            if not candidates.any():
                continue
            t = int(rng.choice(ts[candidates]))
            st = RP.advance_to(ep.shard, ep.slot, t)
            _, ks = RP._slot_keys(ep.shard, ep.slot)
            observed = acts[t : t + 4]
            ref = D.frames_of(ep, t, t + 4)
            cases = np.tile(observed, (7, 1))
            cases[:6, 0] = actions
            traces = [run(st, ks[t : t + 4], jnp.asarray(a)) for a in cases]
            pos, fr, r, end, terrain = [np.stack(z) for z in zip(*traces)]
            diff = np.abs(
                np.concatenate((np.asarray(render(st))[None], fr[-1])).astype(int) - ref.astype(int)
            )
            exact = [
                not diff.any(),
                np.array_equal(st.player_position, xy[base + t]),
                np.array_equal(pos[-1], xy[base + t + 1 : base + t + 5]),
                np.array_equal(r[-1], fields["rewards"][t : t + 4]),
                np.array_equal(end[-1], fields["terminated"][t : t + 4]),
                np.array_equal(terrain[-1], tiles[base + t + 1 : base + t + 5].reshape(4, -1)),
            ]
            if not all(exact):
                fail.append(dict(ep=ep.key, t=t, exact=list(map(bool, exact)), maxdiff=int(diff.max())))
                continue
            for k, v in dict(
                pos=pos[:6],
                frame=fr[:6],
                reward=r[:6],
                end=end[:6],
                terrain=terrain[:6],
                initial=xy[base + t],
                before=tiles[base + t].reshape(-1),
                actions=cases[:6],
                light=light[base + t],
            ).items():
                data.setdefault(k, []).append(v)
            rows.append(dict(ep=ep.key, t=t, cohort=group, recorded=int(acts[t])))
            used.add(ep.key)
            good += 1
            if good % 16 == 0:
                print(group, good, len(fail), round(time.monotonic() - start), flush=True)
            if good == n:
                break
        assert good == n
    z = {k: np.stack(v) for k, v in data.items()}
    np.savez_compressed(OUT / "engine.npz", **z)
    delta = z["pos"][:, :, 0].astype(int) - z["initial"][:, None].astype(int)
    assert not delta[:, [0, 5]].any()
    np.savez_compressed(OUT / "facts.npz", **{k: v for k, v in z.items() if k != "frame"})
    report = dict(roots=rows, excluded=fail, prior_excluded=len(exclude), elapsed=time.monotonic() - start)
    (OUT / "roots.json").write_text(json.dumps(report, indent=1) + "\n")
    print("complete", len(rows), "roots", np.bincount(delta.any(-1).sum(-1)), flush=True)


if __name__ == "__main__":
    main()
