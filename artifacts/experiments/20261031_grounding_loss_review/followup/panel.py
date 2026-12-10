"""Exact fixed-world renderer panel; labels select/diagnose, never train the model."""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import json
from pathlib import Path
import jax
import numpy as np
from artifacts.eda import replay as RP

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def main():
    L = dict(np.load(ROOT/'artifacts/eda/s0/s0_dev_labels.npz'))
    so = np.r_[0, np.cumsum(L['ep_T']+1)]
    rng = np.random.default_rng(61031)
    rows = []
    for name in ('bright', 'dark'):
        pool = []
        for e in range(200):
            ts = np.arange(9, int(L['ep_T'][e])+1)
            light = L['s_light'][so[e]+ts]
            ts = ts[light >= .8 if name == 'bright' else light <= .15]
            if len(ts):
                # A single candidate per episode avoids long-episode domination.
                t = int(rng.choice(ts))
                pool.append(dict(episode=e, t=t, stratum=name, light=float(L['s_light'][so[e]+t]),
                                 shard=int(L['ep_shard'][e]), slot=int(L['ep_slot'][e])))
        assert len(pool) >= 16
        rows += [pool[i] for i in rng.choice(len(pool), 16, replace=False)]
    _, _, _, _, frame = RP.env_and_render()
    all_frames = []
    for i, row in enumerate(rows):
        state = RP.advance_to(row['shard'], row['slot'], row['t'])
        actual = np.asarray(frame(state))
        recorded = RP.episode_fields(row['shard'], row['slot'])['observations'][row['t']].numpy()
        row['replay_pixel_max'] = int(np.abs(actual.astype(int)-recorded.astype(int)).max())
        assert row['replay_pixel_max'] == 0
        ff = np.stack([np.asarray(frame(state.replace(state_rng=jax.random.PRNGKey(610310+j))))
                       for j in range(8)])
        assert np.array_equal(ff[:, 49:], np.broadcast_to(ff[0, 49:], ff[:, 49:].shape))
        if row['stratum'] == 'bright':
            assert np.array_equal(ff, np.broadcast_to(ff[0], ff.shape))
        all_frames.append(ff)
        print('rendered', i+1, row, flush=True)
    np.savez_compressed(HERE/'panel.npz', frames=np.stack(all_frames))
    (HERE/'panel.json').write_text(json.dumps({'rows':rows, 'noise_keys':list(range(610310,610318))}, indent=2))


if __name__ == '__main__':
    main()
