"""Independent mechanical validation and bootstrap intervals; no new predictions."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from . import run as R

def reward_marginalization_check():
    # Analytical toy: P(reward)=[.2,.3,.5], reward=[-.2,0,.8],
    # continuation logits=[-2,0,8]. This catches conditioning/index/sampling errors.
    class Outcome:
        bin_value = torch.tensor([-.2, 0., .8], device=R.DEV)
        def features(self, b, embed):
            return b
        def bin_logp(self, h):
            return torch.log(torch.tensor([.2, .3, .5], device=h.device)).expand(len(h), -1)
        def cont_logit(self, h, r):
            return 10 * r
    model = SimpleNamespace(belief=SimpleNamespace(percept_embed=lambda p: p.v), outcome=Outcome())
    belief = torch.zeros(4, 2, device=R.DEV)
    parts = (torch.zeros(4, 1, 81, 16, device=R.DEV), torch.zeros(4, 1, 9, 64, device=R.DEV),
             torch.zeros(4, 1, 8, device=R.DEV))
    value = R.heads(model, {'p1': {'precision': 'float32'}}, belief, parts,
                    torch.ones((4, 2), device=R.DEV, dtype=torch.long))
    expected = {'expected_reward': .36, 'negative_reward': .2,
        'death': .2 / (1 + math.exp(-2)) + .3 * .5 + .5 / (1 + math.exp(8))}
    errors = {k: max(abs(v - expected[k]) for v in values) for k, values in value.items()}
    assert max(errors.values()) < 1e-6, errors
    return {'expected': expected, 'max_errors': errors}

@torch.inference_mode()
def gpu_checks():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    R.check_pins()
    toy = reward_marginalization_check()
    model, cfg, _ = R.N.load('f3')
    bank = torch.load(R.HERE / 'bank.pt', weights_only=False)
    checks = []
    for index in (0, 49, 99, 149, 199, 249):
        row = bank[index]
        state = R.N.prefix(model, cfg, row)
        P, _, memory, _, _, _ = R.prepare(model, cfg, row, state, False)
        perm = torch.tensor([6, 4, 2, 0, 5, 3, 1], device=R.DEV)
        with R.TR.autocast(R.DEV, cfg):
            def compute(Q):
                tok = model.belief.tokens(model.belief.percept_embed(Q)[:, None],
                    state['reward'].expand(7, 1), state['terminated'].expand(7, 1),
                    torch.zeros((7, 1), device=R.DEV, dtype=torch.long))
                y, _ = model.belief(tok, R.N.expand_carry(state['carry'], 7))
                return model.belief.memory(y[:, 1].float())
            Q = R.M.Percept(*(v[perm] for v in P.parts()), P.fix[perm])
            shuffled = compute(Q)[torch.argsort(perm)]
            assert torch.equal(shuffled, memory), ('batch-order dependence', index)
            Q = R.M.Percept(*(v[:1].expand_as(v) for v in P.parts()), P.fix[:1].expand_as(P.fix))
            duplicated = compute(Q)
            assert torch.equal(duplicated, duplicated[:1].expand_as(duplicated)), ('row-position artifact', index)
        checks.append({'index': index, 'batch_permutation_bitwise_equal': True,
                       'identical_input_rows_bitwise_equal': True})
        R.D.RP._shard.cache_clear()
    R.write('GPU_AUDIT.json', {'reward_formula_toy': toy, 'row_order_checks': checks})

def auc_ci(prob, labels, cow=False, dtype=np.float64, conditional=True):
    n = len(labels) // 3
    yy, pp = np.asarray(labels).reshape(n, 3), np.asarray(prob, dtype=dtype).reshape(n, 3, 3)
    scores = pp[..., 1] / (pp[..., 1] + pp[..., 2] + 1e-15) if cow and conditional else pp[..., 1]
    pos = scores[yy == 1]
    neg = scores[yy == 2].reshape(n, 1) if cow else scores[yy != 1].reshape(n, 2)
    comparison = (pos[:, None, None] > neg[None]).astype(float)
    comparison += .5 * (pos[:, None, None] == neg[None])
    pair = comparison.sum(-1)
    w = np.random.default_rng(961107).multinomial(n, np.full(n, 1 / n), size=2000)
    boot = np.einsum('bi,ij,bj->b', w, pair, w, optimize=True) / (n * n * neg.shape[1])
    return {'mean': float(pair.mean() / neg.shape[1]), 'ci95': np.quantile(boot, [.025, .975]).tolist()}

def postprocess():
    from .analyse import interval
    R.check_pins()
    features = torch.load(R.HERE / 'features.pt', weights_only=True)
    assert torch.equal(features['fine'][:, 0], features['fine'][:, 3])
    assert torch.equal(features['fine'][:, 0], features['fine'][:, 6])
    assert len(features['memory']) == 250
    results = json.loads((R.HERE / 'native_results.json').read_text())
    context = json.loads((R.HERE / 'SOURCE_CONTEXT.json').read_text())['rows']
    selected = [i for i, c in enumerate(context) if c['no_hostile_last8']]
    prior = {}
    for name, indices in [('no_hostile_last8', selected), ('recent_hostile', [i for i in range(250) if i not in selected])]:
        a = np.array([[np.mean(c['death']) for c in results[i]['native']] for i in indices])
        prior[name] = {'scenes': len(a), 'death_means': a.mean(0).tolist(),
            'fine-empty': interval(a[:, 2] - a[:, 0]), 'both-empty': interval(a[:, 1] - a[:, 0])}
    R.write('CONTEXT_SUBGROUPS.json', prior)
    predictions = json.loads((R.HERE / 'probe_predictions.json').read_text())
    out = {}
    for tag, r in predictions.items():
        # Preserve the reader's ORIGINAL scoring precision when handling ties.
        # Conditional P(z | z or cow) can be nearly tied; float64 recomputation
        # of float32 ratios changes their ordering without changing predictions.
        dtype = np.float64 if '_linear_' in tag else np.float32
        out[tag] = {'zombie_auroc': auc_ci(r['prob'], r['y'], dtype=dtype),
            'zombie_cow_conditional_auroc': auc_ci(r['prob'], r['y'], cow=True, dtype=dtype),
            'zombie_cow_raw_score_auroc': auc_ci(r['prob'], r['y'], cow=True, dtype=dtype, conditional=False)}
    original = json.loads((R.HERE / 'probe_results.json').read_text())
    for r in original:
        tag = f"{r['feature']}_{r['route']}_{r['task']}_{r['family']}_{r['seed']}"
        assert abs(out[tag]['zombie_auroc']['mean'] - r['zombie_auroc']) < 1e-10
        assert abs(out[tag]['zombie_cow_conditional_auroc']['mean'] - r['zombie_cow_auroc']) < 1e-10
    R.write('PROBE_AUC_INTERVALS.json', out)
    R.write('POSTPROCESS_AUDIT.json', {'raw_fine_coarse_arm_is_exactly_uninformative': True,
        'row_count': 250, 'heldout_probe_scenes': 50, 'bootstrap_unit': 'background episode',
        'audit_script_sha256': R.sha(__file__), 'main_pins_sha256': R.sha(R.HERE / 'PINS.json')})

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    gpu_checks() if args.gpu else postprocess()
