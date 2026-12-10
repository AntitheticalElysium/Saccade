"""Fixed-budget held-background readers and paired scene-level native intervals."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from .run import HERE, ROOT, write, check_pins

ROUTES = {'both': [0, 1, 5], 'fine': [0, 2, 4], 'coarse': [0, 3, 6]}

def interval(values, seed=961107):
    x = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boot = x[rng.integers(len(x), size=(2000, len(x)))].mean(1)
    return {'mean': float(x.mean()), 'ci95': np.quantile(boot, [.025, .975]).tolist(), 'scenes': len(x)}

def metrics(prob, y):
    pred = prob.argmax(-1)
    groups = len(y) // 3
    accuracy = (pred == y).reshape(groups, 3).mean(-1)
    nc = y != 0
    return {'accuracy': interval(accuracy), 'zombie_auroc': float(roc_auc_score(y == 1, prob[:, 1])),
        'zombie_cow_auroc': float(roc_auc_score(y[nc] == 1, prob[nc, 1] / (prob[nc, 1] + prob[nc, 2] + 1e-15))),
        'confusion': confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}

def fit_mlp(x, y, test, seed):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[-1], 64), torch.nn.GELU(), torch.nn.Linear(64, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    xx, yy = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    for _ in range(1000):
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(xx), yy)
        loss.backward()
        opt.step()
    with torch.no_grad():
        train_acc = float((model(xx).argmax(-1) == yy).float().mean())
        prob = model(torch.tensor(test)).softmax(-1).numpy()
    return prob, train_acc, model.state_dict()

def readers():
    started = time.time()
    torch.set_num_threads(4)
    feat = torch.load(HERE / 'features.pt', weights_only=True)
    split = np.random.default_rng(961106).permutation(250)
    fit, test = split[:200], split[200:]
    write('probe_split.json', {'fit': fit.tolist(), 'test': test.tolist()})
    # Fixed random permutation of classes within each background, reused for all probes.
    rng = np.random.default_rng(961108)
    control_labels = np.stack([rng.permutation(3) for _ in range(250)])
    true_labels = np.tile(np.arange(3), (250, 1))
    out, predictions, states = [], {}, {}
    for feature in ('fine', 'memory'):
        for route, indices in ROUTES.items():
            X = feat[feature][:, indices].flatten(2).numpy()
            train = X[fit].reshape(600, -1)
            held = X[test].reshape(150, -1)
            mean, std = train.mean(0), train.std(0).clip(min=1e-5)
            train, held = ((x - mean) / std for x in (train, held))
            for task, labels in [('semantic', true_labels), ('control', control_labels)]:
                y, yt = labels[fit].reshape(-1), labels[test].reshape(-1)
                for family, seed in [('linear', 3), ('mlp', 3), ('mlp', 7)]:
                    tag = f'{feature}_{route}_{task}_{family}_{seed}'
                    if family == 'linear':
                        model = LogisticRegression(C=1, max_iter=1000, random_state=seed).fit(train, y)
                        prob = model.predict_proba(held)
                        train_acc = accuracy_score(y, model.predict(train))
                        weights = {'coef': model.coef_, 'intercept': model.intercept_, 'classes': model.classes_}
                    else:
                        prob, train_acc, weights = fit_mlp(train, y, held, seed)
                    result = {'feature': feature, 'route': route, 'task': task, 'family': family, 'seed': seed,
                              'train_accuracy': float(train_acc), **metrics(prob, yt)}
                    out.append(result)
                    predictions[tag] = {'prob': prob.tolist(), 'y': yt.tolist()}
                    states[tag] = {'weights': weights, 'mean': mean, 'std': std}
                    write('probe_results.json', out)
                    print(tag, 'accuracy', round(result['accuracy']['mean'], 4), 'AUROC',
                          round(result['zombie_auroc'], 4), flush=True)
    torch.save(states, HERE / 'probe_models.pt')
    write('probe_predictions.json', predictions)
    return {'fits': len(out), 'seconds': time.time() - started}

def native():
    rows = json.loads((HERE / 'native_results.json').read_text())
    bank = torch.load(HERE / 'bank.pt', map_location='cpu', weights_only=False)
    assert len(rows) == len(bank) == 250
    summary = {'conditions': {}, 'paired_contrasts': {}, 'real_successor': {}, 'oracle': {}}
    for metric in ('death', 'negative_reward', 'expected_reward', 'zombie_local', 'zombie_any'):
        # Average samples within each scene; bootstrap independent scenes, not draws.
        a = np.array([[np.mean(c[metric]) for c in r['native']] for r in rows])
        summary['conditions'][metric] = {name: interval(a[:, j]) for j, name in enumerate(
            ['empty', 'both', 'fine', 'coarse', 'cow_fine', 'natural_both'])}
        contrasts = [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (2, 4), (1, 2)]
        names = ['both-empty', 'fine-empty', 'coarse-empty', 'cow_fine-empty', 'natural_both-empty',
                 'fine-cow_fine', 'both-fine']
        summary['paired_contrasts'][metric] = {name: interval(a[:, j] - a[:, k])
                                              for name, (j, k) in zip(names, contrasts)}
        real = np.array([[np.mean(c[metric]) for c in r['real_successor']] for r in rows])
        summary['real_successor'][metric] = {name: interval(real[:, j]) for j, name in enumerate(['empty', 'zombie', 'cow'])}
    for field in ('done', 'reward', 'health'):
        a = np.array([r[field].mean(-1) for r in bank])
        summary['oracle'][field] = {name: interval(a[:, j]) for j, name in enumerate(['empty', 'zombie', 'cow'])}
    summary['oracle']['nonfatal_zombie_scenes'] = [r['meta'] for r in bank if not r['done'][1].all()]
    summary['connectivity'] = {k: {s: interval([r['connectivity'][k][s] for r in rows])
                                      for s in ('rms', 'max')} for k in ('fine_memory', 'coarse_memory')}
    summary['invariants'] = {'fine_memory_nonzero_scenes': sum(not r['connectivity']['fine_memory']['equal'] for r in rows)}
    write('native_summary.json', summary)
    # Descriptive subgroup checks use the same already-declared bank, no selection changes.
    subgroups = {}
    for label, keep in [('hp1', [r['meta']['hp'] == 1 for r in rows]),
                        ('hp2', [r['meta']['hp'] == 2 for r in rows])]:
        sub = np.array([[np.mean(c['death']) for c in r['native']] for r in rows])[keep]
        subgroups[label] = {'scenes': len(sub), 'death_means': sub.mean(0).tolist(),
                           'fine-empty': interval(sub[:, 2] - sub[:, 0])}
    write('subgroups.json', subgroups)
    return summary

def main():
    check_pins()
    summary = native()
    progress = readers()
    write('ANALYSIS_STATUS.json', {'phase': 'complete', **progress})
    print(json.dumps({'native_death': summary['conditions']['death'], 'reader_work': progress}), flush=True)

if __name__ == '__main__':
    main()
