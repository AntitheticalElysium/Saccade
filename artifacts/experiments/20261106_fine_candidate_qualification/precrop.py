"""Native pre-crop control, CPU reference recurrence, on the fixed passing-source union.

No search expansion, model fitting, sampler or GPU use. Report every retained
case, even if TSP already distinguishes it. Prefix fixations follow S1's seeded
uniform rule, identical across worlds; this is not an own-chooser benefit test.
"""
from . import qualify as Q
import copy
import time

import numpy as np
import torch

M, D = Q.M, Q.D


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    started = time.time()
    rows = Q.json.loads((Q.HERE / 'rows.json').read_text())
    selected = [r for r in rows if any(x['operational_source_gate'] for x in r['readings'].values())]
    models, pins = Q.load_models()
    assert pins == Q.json.loads((Q.HERE / 'PINS.json').read_text())['models']
    output = []
    for name, modules in models.items():
        saved = torch.load(Q.CHECKPOINTS[name], map_location='cpu', weights_only=False, mmap=True)
        cfg = copy.deepcopy(saved['cfg'])
        cfg['belief']['backend'] = 'reference'
        belief = M.Belief(cfg).eval().requires_grad_(False)
        belief.load_state_dict({k[len('belief.'):]: v for k, v in saved['model'].items() if k.startswith('belief.')})
        del saved
        for row in selected:
            r, index = row['meta'], row['index']
            fields = D.RP.episode_fields(r['shard'], r['slot'])
            rng = np.random.default_rng([cfg['p1']['monitor']['fixed_fixation_seed'], r['shard'], r['slot']])
            fixes = torch.as_tensor(np.array([D.fixation_prior(rng, ()) for _ in range(r['t'])]))
            prior, carry = None, belief.initial(1, 'cpu')
            ep = D.Episode(r['shard'], r['slot'], len(fields['actions_taken']), '')
            recs = [[(0, 1, t, *fixes[t].tolist()) for t in range(r['t'])]]
            batch = D.gather([ep], recs)
            # All prefix outcomes come from recorded history, never a future frame.
            reward = torch.as_tensor(batch['reward'])
            terminated = torch.as_tensor(batch['terminated'])
            action = torch.as_tensor(batch['action']).long()
            for start in range(0, r['t'], 64):
                end = min(start + 64, r['t'])
                P = modules['perception'](fields['observations'][None, start:end], fixes[None, start:end])
                tokens = belief.tokens(belief.percept_embed(P), reward[:, start:end], terminated[:, start:end], action[:, start:end])
                y, carry = belief(tokens, carry, backend='reference')
                prior = y[:, -1]
            assert prior is not None
            frames = np.load(Q.HERE / f'pair_{index:02d}.npz')['source']
            x = torch.from_numpy(frames).reshape(-1, 63, 63, 3)
            fix = torch.tensor([min(7, max(1, r['cell'] // 9)), min(7, max(1, r['cell'] % 9))]).expand(len(x), -1)
            cells = M.window(fix)
            slot = int((cells[0] == r['cell']).nonzero()[0, 0])
            P = modules['perception'](x, fix)
            feat = modules['tsp'].predict(prior.expand(len(x), -1), P.p, P.v, cells)
            mean, _ = modules['pixels'](feat, P.v, cells)
            decoded = ((mean[:, slot] + 1) * 127.5).reshape(2, Q.R, -1)
            targets = M.cell_pixels(M.crop(x, fix))[:, slot].float().reshape(2, Q.R, -1)
            contrast = targets[0] - targets[1]
            mask = contrast != 0
            errors = ((decoded[:, None] - targets[None]).square() * mask[None, None]).sum(-1) / mask.sum(-1)[None, None]
            choices = errors.argmin(1)
            present = float((choices[0] == 0).float().mean())
            absent = float((choices[1] == 1).float().mean())
            result = {'world': name, 'index': index, 'meta': r,
                      'prefix_frames': r['t'], 'prefix_fixations': 'S1 fixed uniform seed; full real prefix',
                      'backend': 'CPU float32 reference recurrence',
                      'tsp_present_choice': present, 'tsp_absent_choice': absent,
                      'tsp_already_distinguishes_both_at_75pct': min(present, absent) >= .75,
                      'tsp_choices': choices.tolist(),
                      'fine_present_choice': row['readings'][name]['source']['fine_present_choice'],
                      'fine_absent_choice': row['readings'][name]['source']['fine_absent_choice'],
                      'source_gate': row['readings'][name]['operational_source_gate']}
            output.append(result)
            Q.write('precrop.json', output)
            D.RP._shard.cache_clear()
            print(name, index, r['kind'], 'TSP present/absent', present, absent, flush=True)
        del belief
    assert not torch.cuda.is_initialized()
    Q.write('PRECROP_STATUS.json', {'phase': 'complete', 'seconds': time.time() - started,
                                  'cuda_initialized': False, 'case_worlds': len(output)})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        Q.write('PRECROP_STATUS.json', {'phase': 'failed', 'error': repr(exc)})
        raise
