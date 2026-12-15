"""CPU replay and independent rendering; never imports or initializes a GPU model."""
from . import qualify as Q
import jax
import numpy as np
import torch


def main():
    assert jax.default_backend() == 'cpu'
    source = Q.json.loads((Q.HERE / 'rows.json').read_text())
    primary = [r for r in source if r['readings']['f3']['operational_source_gate']]
    assert [r['index'] for r in primary] == [20, 27]
    controls = [r for r in source if r['meta']['kind'] in ('zombies', 'skeletons')
                and not r['meta']['f3']['missed']]
    assert [r['index'] for r in controls] == [0, 1, 5, 6, 10, 11, 12, 17]
    _, _, _, _, render = Q.D.RP.env_and_render()
    render_keys = jax.jit(jax.vmap(lambda st, key: render(st.replace(state_rng=key)), in_axes=(None, 0)))
    rows = []
    for entry in controls + primary:
        r, index = entry['meta'], entry['index']
        st = Q.D.RP.advance_to(r['shard'], r['slot'], r['t'])
        actual = np.asarray(render(st))
        stored = Q.D.RP.episode_fields(r['shard'], r['slot'])['observations'][r['t']].numpy()
        assert np.array_equal(actual, stored)
        absent = Q.remove(st, r)
        role = 'primary' if index in (20, 27) else 'control'
        if role == 'primary':
            keys = jax.random.split(jax.random.PRNGKey(9110600 + index), 32)
            frames = np.stack([np.asarray(render_keys(s, keys)) for s in (st, absent)])
        else:
            frames = np.stack([actual, np.asarray(render(absent))])[:, None]
        bank = np.load(Q.HERE / f'pair_{index:02d}.npz')
        region = bank['region']
        assert (region == region[0, 0]).all(), 'the forecast region must be fixed for these sources'
        rows.append({'index': index, 'meta': r, 'role': role, 'source': frames,
                     'future': bank['future'], 'truth': bank['truth'], 'region': region[0, 0],
                     'prior_qualification': entry['readings']})
        Q.D.RP._shard.cache_clear()
        print('prepared', role, index, frames.shape, flush=True)
    torch.save(rows, Q.HERE / 'native_sources.pt')
    Q.write('NATIVE_SOURCE_PINS.json', {'source_sha256': Q.sha(Q.HERE / 'native_sources.pt'),
             'script_sha256': Q.sha(Q.HERE / 'prepare_native_sources.py'),
             'plan_sha256': Q.sha(Q.HERE / 'NATIVE_PLAN.md'),
             'qualification_rows_sha256': Q.sha(Q.HERE / 'rows.json'),
             'primary': [r['index'] for r in primary], 'controls': [r['index'] for r in controls]})
    assert not torch.cuda.is_initialized()


if __name__ == '__main__':
    main()
