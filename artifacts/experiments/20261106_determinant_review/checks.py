"""Read-only CPU audit of Claude's completed evidence and proposed verdicts.

No generation, world training, or changes to the reviewed experiment folders.
New post-hoc probe comparison is explicitly matched binary versus binary.
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import hashlib
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

R = importlib.import_module('artifacts.experiments.20261106_determinant_routes.routes')
ROOT, HERE = R.TR.ROOT, Path(__file__).resolve().parent

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def probes():
    h = ROOT / 'artifacts/experiments/20261106_mamba_hostile_path'
    f = torch.load(h / 'features.pt', weights_only=True)
    split = json.loads((h / 'probe_split.json').read_text())
    fit, test = np.array(split['fit']), np.array(split['test'])
    out = {}
    for feature in ('fine', 'embedding', 'belief', 'memory'):
        X = f[feature].flatten(2).double().numpy()
        result = {}
        for name, z, c in [('zombie_cow', 2, 4), ('zombie_empty', 2, 0)]:
            for mode in ('absolute', 'paired_reference'):
                XX = X if mode == 'absolute' else X - X[:, :1]
                train = np.concatenate([XX[fit, z], XX[fit, c]])
                held = np.concatenate([XX[test, z], XX[test, c]])
                y = np.r_[np.ones(len(fit)), np.zeros(len(fit))]
                yt = np.r_[np.ones(len(test)), np.zeros(len(test))]
                mean, sd = train.mean(0), train.std(0).clip(1e-12)
                model = LogisticRegression(C=1, max_iter=5000).fit((train - mean) / sd, y)
                prob = model.predict_proba((held - mean) / sd)[:, 1]
                result[f'{name}_{mode}'] = {'accuracy': float(((prob > .5) == yt).mean()),
                    'auroc': float(roc_auc_score(yt, prob))}
        dz, dc = X[:, 2] - X[:, 0], X[:, 4] - X[:, 0]
        u = dz[fit].mean(0)
        absolute_rank = (X[test, 2] @ u) > (X[test, 4] @ u)
        paired_rank = (dz[test] @ u) > (dc[test] @ u)
        assert np.array_equal(absolute_rank, paired_rank)
        result['pair_rank_reference_cancels_exactly'] = True
        result['pair_rank_accuracy'] = float(paired_rank.mean())
        out[feature] = result
    return out

def verdict_checks():
    xor = R.route(np.tile([0., 1., 1., 0.], (20, 1)), np.ones(20))
    assert xor['verdict'] == 'NONE' and xor['C']['est'] == xor['M']['est'] == 1
    smoke = json.loads((ROOT / 'artifacts/experiments/20261106_determinant_routes/smoke/routes.json').read_text())
    energy = smoke['energy']
    # An actual instrument-level contradiction, not a scientific smoke inference.
    assert energy['availability']['s6_det_0.1']['class'] == 'READABLE'
    assert energy['locus'].startswith('NOT AT INPUT')
    rng = np.random.default_rng(908)
    bg = rng.normal(0, .1, (100, 1))
    full = np.stack([np.c_[bg[:, 0] + 1, bg[:, 0] - 1],
                     np.c_[bg[:, 0] - 1, bg[:, 0] + 1]], axis=1)
    pooled = full.mean(-1, keepdims=True)
    assert np.array_equal(pooled[:, 0], pooled[:, 1])
    return {'xor_returns_none_despite_both_routes_changing_output': xor,
        'actual_smoke_energy': {'locus': energy['locus'],
            'determinant_cache_accuracy': energy['availability']['s6_det_0.1']['accuracy'],
            'consequence_mean_cache_accuracy': energy['availability']['s6_cons_0.1']['accuracy']},
        'pooling_counterexample': {'full': R.readability(torch.tensor(full), np.arange(100)),
                                   'pooled': R.readability(torch.tensor(pooled), np.arange(100))}}

def population_audit():
    L = dict(np.load(ROOT / 'artifacts/eda/s0/s0_dev_labels.npz'))
    T = R.CV.transitions(L)
    _, candidates = R.candidates(L)
    light = np.where(L['s_light'][T['g']] >= .5, 'day', 'night')
    source = {}
    for kind, n in R.KINDS.items():
        j = R.choose(T, L, candidates[kind], n // 2 if kind == 'sleep' else n,
                     2 if kind in R.SLOT else 1, light if kind == 'sleep' else None)
        ep, count = np.unique(T['ep'][j], return_counts=True)
        source[kind] = {'selected_pairs_before_simulator_check': len(j), 'episodes': len(ep),
            'max_pairs_per_episode': int(count.max()),
            'count_histogram': dict(zip(*[a.tolist() for a in np.unique(T['inv'][j, 2 if kind == 'coal' else 0], return_counts=True)])) if kind in R.SLOT else None}
    raw = dict(np.load(R.CV.HERE / 'readings/raw.npz'))
    declared = json.loads((R.CV.HERE / 'readings/curves.json').read_text())['readings']
    point_checks = {}
    for name, pop, event, one, zero in [
        ('wake_value', 'asleep', 'awake', ['e9'], ['e8_fresh']),
        ('cooldown', 'zombie', 'damage', ['awake_ready_safe'], ['awake_cooling_safe']),
        ('lethality', 'zombie', 'death', ['awake_ready_lethal'], ['awake_ready_safe']),
        ('sleep_attack', 'zombie', 'damage', ['asleep_ready_lethal', 'asleep_ready_safe'], ['asleep_cooling_lethal', 'asleep_cooling_safe']),
        ('cow_kill', 'hit', 'cow', ['cow_kill'], ['cow_hit']),
        ('zombie_kill', 'hit', 'zombie', ['zombie_kill'], ['zombie_hit'])]:
        o = {k.split('/', 1)[1]: v for k, v in raw.items() if k.startswith(pop + '/')}
        j = o['j']
        if event == 'awake':world, truth = o['gen_asleep'] < .5, T['true_awake'][j]
        elif event == 'damage':world, truth = o['gen_hud63'] < T['body'][j, 0], T['true_body'][j, 0] < T['body'][j, 0]
        elif event == 'death':world, truth = o['gen_hud63'] == 0, T['true_term'][j]
        else:
            kind, code = R.CV.MOB[event]
            world, truth = o['gen_kind'] != code, ~T['true_on'][kind][j]
        m1, m0 = np.isin(o['stratum'], one), np.isin(o['stratum'], zero)
        w, t = [float(world[m].mean()) for m in (m1, m0)], [float(truth[m].mean()) for m in (m1, m0)]
        contrast = (w[0] - w[1]) / (t[0] - t[1])
        assert np.allclose(w, declared[name]['world'], atol=1e-12, rtol=0)
        assert np.allclose(t, declared[name]['true'], atol=1e-12, rtol=0)
        assert abs(contrast - declared[name]['T']['est']) < 1e-12
        point_checks[name] = {'world': w, 'recorded': t, 'T': contrast, 'matches': True}
    heads = {}
    for pop, p_key, frame in [('asleep', 'gen_unlock_p', None), ('zombie', 'gen_term_p', None), ('zombie', 'gen_neg_p', None)]:
        o = {k.split('/', 1)[1]: v for k, v in raw.items() if k.startswith(pop + '/')}
        j, prob = o['j'], o[p_key]
        if pop == 'asleep':
            mask = ~T['ach'][j, R.CV.WAKE_UP] & (T['body'][j, 3] <= 8)
            event = o['gen_asleep'] < .5
        else:
            mask = np.ones(len(j), bool)
            event = o['gen_hud63'] == 0 if p_key == 'gen_term_p' else o['gen_hud63'] < T['body'][j, 0]
        heads[f'{pop}_{p_key}'] = {'expected_probability': float(prob[mask].mean()),
            'frame_event_rate': float(event[mask].mean()),
            'head_mass_without_frame_event': float(prob[mask & ~event].sum() / prob[mask].sum()),
            'threshold_precision': float(event[mask & (prob > .5)].mean())}
    geo = json.loads((R.CV.HERE / 'readings/geometry.json').read_text())
    joined = [r for r in geo['joined'] if r['histories'] >= 25]
    rho = spearmanr([r['mining_exposure'] for r in joined], [r['success'] for r in joined])
    within = {}
    for kind in R.CV.MINING:
        group = [r for r in joined if r['kind'] == kind]
        rho_item = float(spearmanr([r['mining_exposure'] for r in group], [r['success'] for r in group]).statistic) if len(group) >= 2 else None
        within[kind] = {'steps': len(group), 'spearman': rho_item if rho_item is not None and np.isfinite(rho_item) else None}
    Lt = dict(np.load(ROOT / 'artifacts/eda/s0/s0_train400_labels.npz'))
    held = np.repeat(np.arange(len(Lt['ep_T'])), Lt['ep_T'] + 1) % 10 == 9
    majority = {name: float(np.bincount(Lt['s_inv'][held, col].clip(0, 9)).max() / held.sum())
                for name, col in [('wood', 0), ('stone', 1), ('coal', 2), ('iron', 3)]}
    # Audit the use of global slot identity across hidden intervals in the proposed 'ceiling'.
    j = raw['hit/j'][::R.CV.K]
    starts = np.r_[0, np.cumsum(L['ep_T'] + 1)]
    gaps, old_hits, examples = 0, 0, []
    for x in j:
        g, e = int(T['g'][x]), int(T['ep'][x])
        kind = 'cows' if T['on']['cows'][x].any() else 'zombies'
        z = int(T['on'][kind][x].argmax())
        s, gap, history_hit, cross_hit = g - 1, False, False, False
        while s >= starts[e] and L[f's_{kind}_m'][s, z]:
            rel = L[f's_{kind}_p'][s, z].astype(int) - L['s_pos'][s]
            visible = abs(rel[0]) <= 3 and abs(rel[1]) <= 4
            gap |= not visible
            direction = R.CV.IF.DIRS[L['s_dir'][s]]
            faced = (L[f's_{kind}_p'][s, z] == L['s_pos'][s] + direction).all()
            hit = faced and L['t_action'][x - (g - s)] == R.CV.DO and not L['s_sleep'][s]
            history_hit |= hit
            cross_hit |= gap and hit
            s -= 1
        gaps += gap
        old_hits += cross_hit
        if cross_hit and len(examples) < 3:examples.append({'j': int(x), 'ep': e, 'frame': g - int(starts[e]), 'kind': kind})
    return {'source_counts': source, 'six_curve_point_checks': point_checks, 'head_probability_mass': heads,
        'exposure_correlation': {'steps': len(joined), 'pooled_spearman': float(rho.statistic), 'within_item': within},
        'transfer_majority_baselines': majority,
        'history_heuristic': {'kill_rows': len(j), 'rows_with_invisible_interval_followed_by_same_global_slot': int(gaps),
            'rows_using_hits_before_invisible_interval': int(old_hits), 'examples': examples}}

def main():
    torch.set_num_threads(2)
    paths = [ROOT / f'artifacts/experiments/{folder}/{file}' for folder, file in [
        ('20261106_determinant_routes', 'PLAN.md'), ('20261106_determinant_routes', 'routes.py'),
        ('20261106_determinant_routes', 'smoke/routes.json'), ('20261106_determinant_curves', 'curves.py'),
        ('20261106_determinant_curves', 'readings/raw.npz'), ('20261106_determinant_curves', 'readings/geometry.json'),
        ('20261106_mamba_hostile_path_review', 'REVIEW.md'), ('20261106_mamba_hostile_path_review', 'paired.py'),
        ('20261106_mamba_hostile_path_review', 'fusion_split.py')]]
    result = {'reviewed_files': {str(p.relative_to(ROOT)): sha(p) for p in paths},
        'verdict_checks': verdict_checks(), 'matched_binary_probes': probes(), 'population_audit': population_audit()}
    (HERE / 'CHECKS.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2), flush=True)

if __name__ == '__main__':
    main()
