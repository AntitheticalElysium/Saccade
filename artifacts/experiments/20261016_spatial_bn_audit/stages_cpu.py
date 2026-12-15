"""Bounded CPU stage-localization readers for R58; consumes root's frozen cache.

Only supervised diagnostic readers are fitted, never encoder/world weights or
BN statistics. Post-GELU wide readers have more capacity; FIT-only PCA192 and a
bounded nonlinear final-state reader are separating controls, not new worlds.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['EVAL_DEVICE'] = 'cpu'
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/eda/spatial_bn_audit_v1'
CKPT = ROOT / 'artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/step-010000.pt'
CAP = 16000
LAMBDAS = (1e-4, 1e-2)
SEED = 20261094


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(scores, labels):
    result = {}
    for c, name in enumerate(('zombie', 'cow')):
        score, label = scores[:, c].double(), labels[:, c].bool()
        npos, nneg = int(label.sum()), int((~label).sum())
        if not npos or not nneg:
            result[name] = {'ap': None, 'auc': None, 'positive': npos, 'total': len(label)}
            continue
        order = score.argsort(descending=True)
        s, l = score[order], label[order].double()
        end = torch.cat([s[1:] != s[:-1], torch.ones(1, dtype=torch.bool)])
        tp = l.cumsum(0)[end]
        total = torch.arange(1, len(l) + 1, dtype=torch.float64)[end]
        fp = total - tp
        dtp = tp - torch.cat([torch.zeros(1, dtype=torch.float64), tp[:-1]])
        ap = ((tp / total) * dtp).sum() / npos
        auc = torch.trapezoid(torch.cat([torch.zeros(1, dtype=torch.float64), tp / npos]),
                              torch.cat([torch.zeros(1, dtype=torch.float64), fp / nneg]))
        result[name] = {'ap': float(ap), 'auc': float(auc), 'positive': npos, 'total': len(label)}
    return result


def design(x):
    return torch.cat([x.double(), torch.ones(len(x), 1, dtype=torch.float64)], 1)


def ridge_grid(x, y):
    a = design(x)
    gram, rhs = a.T @ a, a.T @ y.double()
    scale = gram.trace() / len(gram)
    return {lam: torch.linalg.solve(gram + lam * scale * torch.eye(len(gram), dtype=torch.float64), rhs)
            for lam in LAMBDAS}


def score_ridge(x, weights):
    return torch.cat([design(part) @ weights for part in x.split(4096)]).float()


def choose_ridge(xf, yf, xt, yt, inner_train, inner_valid):
    inner_weights = ridge_grid(xf[inner_train], yf[inner_train])
    validations = {str(lam): metrics(score_ridge(xf[inner_valid], weights), yf[inner_valid])
                   for lam, weights in inner_weights.items()}
    selected = {}
    for name in ('zombie', 'cow'):
        selected[name] = max(LAMBDAS, key=lambda lam: validations[str(lam)][name]['ap'])
    full_weights = ridge_grid(xf, yf)
    scores = torch.stack([score_ridge(xt, full_weights[selected[name]])[:, c]
                          for c, name in enumerate(('zombie', 'cow'))], 1)
    return {'input_dim': xf.shape[1], 'fit_cells': len(xf), 'inner_validation': validations,
            'fit_selected_lambda': selected, 'test': metrics(scores, yt),
            'fixed_lambda_0.01_test': metrics(score_ridge(xt, full_weights[1e-2]), yt)}


def pca192(xf, xt):
    # Center and select directions from FIT only. This is a variance control;
    # low-variance task information can be discarded by PCA.
    mean = xf.double().mean(0)
    centered = xf.double() - mean
    covariance = centered.T @ centered
    values, vectors = torch.linalg.eigh(covariance)
    basis = vectors[:, -192:]
    return ((xf.double() - mean) @ basis).float(), ((xt.double() - mean) @ basis).float(), {
        'fitted_on': 'FIT sampled cells only', 'retained_dim': 192,
        'variance_retained': float(values[-192:].sum() / values.sum()),
    }


def mlp_final(xf, yf, xt, yt, inner_train, inner_valid):
    """One bounded nonlinear readout; select epoch on inner FIT episodes only."""
    torch.manual_seed(SEED)
    initial = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Linear(128, 2)).state_dict()

    def fit(x, y, epochs, validation=None):
        mean, std = x.mean(0), x.std(0).clamp_min(1e-4)
        xs = (x - mean) / std
        model = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Linear(128, 2))
        model.load_state_dict(initial)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        pos_weight = ((len(y) - y.sum(0)) / y.sum(0).clamp_min(1)).clamp_max(100)
        rng = torch.Generator().manual_seed(SEED + 1)
        best, best_epoch, stale, history = -1., 0, 0, []
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(xs), generator=rng)
            for idx in order.split(1024):
                loss = F.binary_cross_entropy_with_logits(model(xs[idx]), y[idx].float(), pos_weight=pos_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if validation is not None and epoch % 5 == 0:
                vx, vy = validation
                model.eval()
                with torch.no_grad():
                    result = metrics(model((vx - mean) / std), vy)
                objective = sum(result[n]['ap'] for n in ('zombie', 'cow')) / 2
                history.append({'epoch': epoch, 'metrics': result})
                if objective > best:
                    best, best_epoch, stale = objective, epoch, 0
                else:
                    stale += 1
                if stale >= 3:
                    break
        return model, mean, std, best_epoch, history

    _, _, _, selected_epoch, history = fit(xf[inner_train], yf[inner_train], 60,
                                           (xf[inner_valid], yf[inner_valid]))
    model, mean, std, _, _ = fit(xf, yf, selected_epoch)
    model.eval()
    with torch.no_grad():
        scores = model((xt - mean) / std)
    return {'architecture': '192 -> Linear128 -> GELU -> Linear2', 'fit_cells': len(xf),
            'max_inner_epochs': 60, 'selected_epoch': selected_epoch, 'inner_validation': history,
            'standardization': 'inner TRAIN for epoch selection; all FIT for final refit',
            'test': metrics(scores, yt),
            'interpretation': 'One supervised nonlinear reader; AP recovery supports accessibility beyond linear decoding, not predictive/world competence.'}


def main():
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT))
    from d4mj.config import load_recipe
    from d4mj.lewm import LeWMProjector
    cache_path = OUT / 'tokens_cache.pt'
    cache = torch.load(cache_path, map_location='cpu', weights_only=False, mmap=True)
    checkpoint = torch.load(CKPT, map_location='cpu', weights_only=False, mmap=True)
    proj = LeWMProjector(192, load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json').encoder).eval()
    proj.load_state_dict(checkpoint['patch_proj'])
    fit, test = cache['fit'], cache['test']
    yf = (fit['vis'][:, 1071:1512].reshape(-1,63,7)[...,:2] > 0).reshape(-1,2)
    yt = (test['vis'][:,1071:1512].reshape(-1,63,7)[...,:2] > 0).reshape(-1,2)
    selection = torch.randperm(len(yf),generator=torch.Generator().manual_seed(SEED))[:CAP]
    groups = fit['episode'].repeat_interleave(63)[selection]
    unique = sorted(set(groups.tolist()))
    order = torch.randperm(len(unique),generator=torch.Generator().manual_seed(SEED+2))
    valid_seeds = {unique[i] for i in order[:max(1,len(unique)//4)].tolist()}
    inner_valid = torch.tensor([int(g) in valid_seeds for g in groups])
    inner_train = ~inner_valid
    yf = yf[selection]
    states = {}
    with torch.no_grad():
        for part, data in [('fit',fit),('test',test)]:
            post, final = [], []
            for tok in data['tokens'].split(32):
                h = proj[0](tok[:,:63])
                bn = proj[1]
                u = (h-bn.running_mean)/(bn.running_var+bn.eps).sqrt()*bn.weight+bn.bias
                g = F.gelu(u)
                post.append(g.reshape(-1,2048))
                final.append(proj[3](g).half().float().reshape(-1,192))
            states[part] = {'post_gelu':torch.cat(post),'final':torch.cat(final)}
            if part == 'fit':
                states[part] = {k:v[selection] for k,v in states[part].items()}
    result = {'checkpoint':str(CKPT.relative_to(ROOT)),'checkpoint_sha256':sha256(CKPT),
              'script_sha256':sha256(Path(__file__)),'cache_sha256':sha256(cache_path),
              'protocol':__doc__,'device':'cpu','threads':2,'fit_cells':len(yf),
              'fit_episode_seeds':unique,'inner_validation_seeds':sorted(valid_seeds),
              'test_cells':len(yt),'stages':{}}
    for stage in ('final','post_gelu'):
        result['stages'][stage] = choose_ridge(states['fit'][stage],yf,states['test'][stage],yt,inner_train,inner_valid)
        (OUT/'stages.json').write_text(json.dumps(result,indent=2)+'\n')
        print(stage,json.dumps(result['stages'][stage]['test']),flush=True)
    xp, tp, info = pca192(states['fit']['post_gelu'],states['test']['post_gelu'])
    result['stages']['post_gelu_pca192'] = choose_ridge(xp,yf,tp,yt,inner_train,inner_valid)
    result['stages']['post_gelu_pca192']['pca'] = info
    (OUT/'stages.json').write_text(json.dumps(result,indent=2)+'\n')
    print('post_gelu_pca192',json.dumps(result['stages']['post_gelu_pca192']['test']),flush=True)
    result['mlp_final'] = mlp_final(states['fit']['final'],yf,states['test']['final'],yt,inner_train,inner_valid)
    (OUT/'stages.json').write_text(json.dumps(result,indent=2)+'\n')
    print('mlp_final',json.dumps(result['mlp_final']['test']),flush=True)


if __name__ == '__main__':
    main()
