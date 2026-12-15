"""CPU-only, model-output-free construction of the predeclared paired bank."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '2')
import hashlib
import json
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
import torch
from saccade import data as D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LABELS = ROOT / 'artifacts/eda/s0/s0_dev_labels.npz'
KINDS = ('zombies', 'cows', 'skeletons', 'arrows')
DIRECTIONS = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]], np.int32)

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def catalogue():
    with np.load(LABELS) as z:
        L = {k: z[k] for k in z.files}
    offsets = np.r_[0, np.cumsum(L['ep_T'] + 1)]
    rows = []
    for e, length in enumerate(L['ep_T']):
        for t in range(8, int(length)):
            i = offsets[e] + t
            hp = int(L['s_body'][i, 0])
            if L['s_sleep'][i] or L['s_light'][i] < .8 or hp not in (1, 2):
                continue
            choices = [(e + k) % 4 for k in range(4)]
            direction = next((j for j in choices
                if L['s_view'][i, 3 + DIRECTIONS[j, 0], 4 + DIRECTIONS[j, 1]] in (2, 7, 13)), None)
            if direction is None:
                continue
            cell = (np.array([3, 4]) + DIRECTIONS[direction]).tolist()
            rows.append({'index': len(rows), 'meta': {'e': e, 't': t,
                'shard': int(L['ep_shard'][e]), 'slot': int(L['ep_slot'][e]),
                'hp': hp, 'light': float(L['s_light'][i]), 'direction': direction,
                'cell': int(cell[0] * 9 + cell[1]), 'action': 0}})
            break
        if len(rows) == 250:
            break
    assert len(rows) == 250, f'Only {len(rows)} eligible independent episodes'
    return rows

def clear(st):
    return st.replace(mob_map=jnp.zeros_like(st.mob_map), **{
        k: getattr(st, k).replace(mask=jnp.zeros_like(getattr(st, k).mask),
                                  health=jnp.zeros_like(getattr(st, k).health)) for k in KINDS})

def add(st, kind, position, health):
    mob = getattr(st, kind)
    mob = mob.replace(position=mob.position.at[0].set(position),
                      mask=mob.mask.at[0].set(True), health=mob.health.at[0].set(health),
                      attack_cooldown=mob.attack_cooldown.at[0].set(0))
    return st.replace(**{kind: mob}, mob_map=st.mob_map.at[position[0], position[1]].set(True))

def main():
    assert jax.default_backend() == 'cpu'
    started = time.time()
    rows = catalogue()
    write('catalogue.json', rows)
    _, _, _, step, render = D.RP.env_and_render()
    def future(s, key):
        _, nxt, reward, done, _ = step(key, s, jnp.asarray(0, jnp.int32))
        return render(nxt), reward, done, nxt.player_health
    many = jax.jit(jax.vmap(future, in_axes=(None, 0)))
    for row in rows:
        r, index = row['meta'], row['index']
        original = D.RP.advance_to(r['shard'], r['slot'], r['t'])
        actual = np.asarray(render(original))
        stored = D.RP.episode_fields(r['shard'], r['slot'])['observations'][r['t']].numpy()
        assert np.array_equal(actual, stored), ('replay mismatch', r)
        assert int(original.player_health) == r['hp'] and not bool(original.is_sleeping)
        empty = clear(original)
        position = original.player_position + jnp.asarray(DIRECTIONS[r['direction']])
        assert int(original.map[position[0], position[1]]) in (2, 7, 13)
        states = (empty, add(empty, 'zombies', position, 5), add(empty, 'cows', position, 3))
        row['source'] = np.stack([np.asarray(render(st)) for st in states])
        row['original'] = actual
        keys = jax.random.split(jax.random.PRNGKey(96110600 + index), 8)
        futures = [jax.tree.map(np.asarray, many(st, keys)) for st in states]
        row['future'] = np.stack([f[0] for f in futures])
        row['reward'] = np.stack([f[1] for f in futures])
        row['done'] = np.stack([f[2] for f in futures])
        row['health'] = np.stack([f[3] for f in futures])
        row['meta']['world_position'] = np.asarray(position).tolist()
        # No selecting on these outcomes; all results remain in bank and report.
        print('built', index, r['e'], r['t'], r['hp'], row['done'].mean(-1).tolist(), flush=True)
        D.RP._shard.cache_clear()
    assert len({r['meta']['e'] for r in rows}) == 250
    torch.save(rows, HERE / 'bank.pt')
    write('catalogue.json', [{'index': r['index'], 'meta': r['meta']} for r in rows])
    summary = {'scenes': len(rows), 'source_order': ['empty', 'zombie', 'cow'],
        'exact_replay_checks': len(rows), 'health_counts': {str(h): sum(r['meta']['hp'] == h for r in rows) for h in (1, 2)},
        'done_rate': np.stack([r['done'] for r in rows]).mean((0, 2)).tolist(),
        'reward_mean': np.stack([r['reward'] for r in rows]).mean((0, 2)).tolist(),
        'seconds': time.time() - started, 'bank_sha256': sha(HERE / 'bank.pt'),
        'plan_sha256': sha(HERE / 'PLAN.md'), 'build_sha256': sha(__file__), 'labels_sha256': sha(LABELS)}
    write('BANK.json', summary)
    assert not torch.cuda.is_initialized()
    print(json.dumps(summary), flush=True)

if __name__ == '__main__':
    main()
