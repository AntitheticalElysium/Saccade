"""Can a coarse key learn which patches are worth reading? (the user, 11-28: run the ceiling and the fit with Gumbel's
temperature fixed; investigate the existing keys.) Offline on coarse_credit.py's dump (CC_DUMP=1: 7.7k owner cells, up
to 24 candidate 3x3 patches each, the exact fp32 benefit of adding each patch to the cell's read, the four credits and
the read's existing keys, values and query). Five folds by episode: every number is on episodes the model never saw.

1) Ceiling: supervised (ListNet on the within-owner z-scored benefit), more inputs each time:
       nsa_key   Native Sparse Attention's form: query . (mean key + MLP over the patch's 9 keys with their positions)
       mlp_k     an unconstrained MLP on the query and the patch's 9 keys
       mlp_kv    + the patch's 9 values
       mlp_kvo   + the cell's base read output
2) The learning signals, each training nsa_key, Gumbel's temperature fixed (scores standardised within the candidate
   pool so Gumbel Reranking's kappa = 1, tau = 0.5 weigh them against the noise at its own scale; relaxed top-8):
       exact (the benefit), gumbel (its first-order credit), clara (CLaRa's sequential straight-through top-8, same
       tau), nsa (the coarse-logit gradient, linear in the score as in NSA)
3) The existing keys: within-owner rank correlation of the benefit with the parts of the read's own logit (content,
   place, screen + kind, frame bias), age, own place, lighting change, and redundancy with the base's view of the place.

    LOC_DEVICE=cuda PYTHONPATH=$PWD .venv/bin/python -m artifacts.experiments.20261127_cache_free.coarse_offline
"""
import json

import numpy as np
import torch
from torch import nn

from .cache_free import OUT, DEV

C_MAX, K_SEL, TAU, KAPPA = 24, 8, 0.5, 1.0
EPOCHS, BATCH, LR = 30, 128, 1e-3


def load():
    D = torch.load(OUT / 'coarse_dump.pt', weights_only=False)
    M = len(D)
    h, c0, t, E = D[0]['k'].shape
    d = D[0]['v'].shape[-1]
    T = {'q': torch.zeros(M, h, E, dtype=torch.float16), 'k': torch.zeros(M, h, C_MAX, t, E, dtype=torch.float16),
         'v': torch.zeros(M, h, C_MAX, t, d, dtype=torch.float16), 'o': torch.zeros(M, h, d, dtype=torch.float16),
         'tv': torch.zeros(M, C_MAX, t, dtype=torch.bool), 'cm': torch.zeros(M, C_MAX, dtype=torch.bool)}
    for key in ('benefit', 'gumbel', 'clara', 'nsa', 'readlin', 'age', 'own', 'ldist', 'red', 'pooled', 'full'):
        T[key] = torch.full((M, C_MAX), float('nan'))
    T['comp'] = torch.full((M, C_MAX, 4), float('nan'))
    meta = {k_: np.array([x[k_] for x in D]) for k_ in ('hist', 'level', 'episode', 'lane', 'tq')}
    for i, x in enumerate(D):
        c = x['k'].shape[1]
        T['q'][i], T['o'][i] = x['q'], x['o']
        T['k'][i, :, :c], T['v'][i, :, :c], T['tv'][i, :c], T['cm'][i, :c] = x['k'], x['v'], x['tv'], True
        for key in ('benefit', 'gumbel', 'clara', 'nsa', 'readlin', 'age', 'own', 'ldist', 'red', 'pooled', 'full'):
            T[key][i, :c] = x[key].float()
        T['comp'][i, :c] = x['comp'].float()
    return T, meta


def spearman_rows(s, b, cm):
    """Within-owner Spearman and top-1 hit (means over owners); the value captured, pooled over owners (the chosen
    patches' total benefit over the best possible): by the top 1, and by the top 8 against the 8 best."""
    rho, top, c1, b1, c8, b8 = [], [], 0., 0., 0., 0.
    for i in range(len(s)):
        m = cm[i]
        x, y = s[i][m], b[i][m]
        if len(x) < 4:
            continue
        rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
        rho.append(np.corrcoef(rx, ry)[0, 1] if rx.std() > 0 and ry.std() > 0 else np.nan)
        top.append(float(np.argmax(x) == np.argmax(y)))
        c1 += y[np.argmax(x)]; b1 += max(y.max(), 0.)
        k = min(K_SEL, len(x))
        c8 += y[np.argsort(-x)[:k]].sum(); b8 += np.sort(y)[::-1][:k].clip(min=0).sum()
    return {"spearman": float(np.nanmean(rho)), "top1": float(np.mean(top)), "value_top1": float(c1 / b1), "value_top8": float(c8 / b8)}


class Scorer(nn.Module):
    def __init__(self, kind, E, d, t=9):
        super().__init__()
        self.kind = kind
        if kind == 'nsa_key':
            self.mlp = nn.Sequential(nn.LayerNorm(t * E + t), nn.Linear(t * E + t, 256), nn.GELU(), nn.Linear(256, E))
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        else:
            n_in = E + t * E + t + (t * d if kind in ('mlp_kv', 'mlp_kvo') else 0) + (d if kind == 'mlp_kvo' else 0)
            self.mlp = nn.Sequential(nn.LayerNorm(n_in), nn.Linear(n_in, 256), nn.GELU(), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, q, k, v, o, tv):                                   # q [B,h,E] k [B,h,c,t,E] v [B,h,c,t,d] o [B,h,d] tv [B,c,t]
        q, k, v, o = q.float(), k.float(), v.float(), o.float()
        m = tv.float()[:, None, :, :, None]
        km = (k * m).flatten(3)
        B, h, c = k.shape[:3]
        valid = tv.float()[:, None].expand(B, h, c, -1)
        if self.kind == 'nsa_key':
            mean = (k * m).sum(3) / m.sum(3).clamp_min(1)
            key = mean + self.mlp(torch.cat([km, valid], -1))
            return torch.einsum('bhe,bhce->bc', q, key) / h
        parts = [q[:, :, None].expand(B, h, c, -1), km, valid]
        if self.kind in ('mlp_kv', 'mlp_kvo'):
            parts.append((v * m).flatten(3))
        if self.kind == 'mlp_kvo':
            parts.append(o[:, :, None].expand(B, h, c, -1))
        return self.mlp(torch.cat(parts, -1)).squeeze(-1).mean(1)


def zscore(s, cm):
    sm = s.masked_fill(~cm, 0.)
    n = cm.sum(-1, keepdim=True).clamp_min(1)
    mu = sm.sum(-1, keepdim=True) / n
    sd = ((s - mu).masked_fill(~cm, 0.).square().sum(-1, keepdim=True) / n).sqrt().clamp_min(1e-6)
    return (s - mu) / sd


def objective(name, s, batch):
    cm = batch['cm']
    if name == 'supervised':                                             # ListNet on the z-scored benefit
        tgt = zscore(batch['benefit'].nan_to_num(0.), cm).masked_fill(~cm, -1e9).softmax(-1)
        return -(tgt * s.masked_fill(~cm, -1e9).log_softmax(-1)).sum(-1).mean()
    if name == 'nsa':                                                    # NSA: the coarse-logit gradient, linear
        return (s * batch['nsa'].nan_to_num(0.)).masked_fill(~cm, 0.).sum(-1).mean()
    z = zscore(s, cm)
    if name == 'clara':                                                  # CLaRa's sequential straight-through top-k
        mask = cm.float()
        J = 0.
        for _ in range(K_SEL):
            soft = ((KAPPA * z + torch.log(mask + 1e-9)) / TAU).softmax(-1)
            J = J + (soft * batch['clara'].nan_to_num(0.)).sum(-1)
            mask = mask * (1 - nn.functional.one_hot(soft.argmax(-1), z.shape[-1]).float())
        return J.mean()
    credit = -batch['benefit'].nan_to_num(0.) if name == 'exact' else batch['gumbel'].nan_to_num(0.)
    g = -torch.log(-torch.log(torch.rand(K_SEL, *z.shape, device=z.device).clamp(1e-9, 1 - 1e-9)))
    mhat = ((g + KAPPA * z.masked_fill(~cm, -1e4)) / TAU).softmax(-1).amax(0)          # Gumbel Reranking's relaxed top-k
    return (mhat * credit).masked_fill(~cm, 0.).sum(-1).mean()


def fit(kind, obj, T, tr, te):
    torch.manual_seed(112804)
    E, d = T['q'].shape[-1], T['v'].shape[-1]
    net = Scorer(kind, E, d).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    G_ = {key: T[key].to(DEV) for key in ('q', 'k', 'v', 'o', 'tv', 'cm', 'benefit', 'gumbel', 'clara', 'nsa')} if 'gpu' not in T else T['gpu']
    T['gpu'] = G_
    tr, te = tr.to(DEV), te.to(DEV)
    g = lambda idx: {key: G_[key][idx] for key in G_}
    for ep in range(EPOCHS):
        perm = tr[torch.randperm(len(tr))]
        for a in range(0, len(perm), BATCH):
            b = g(perm[a:a + BATCH])
            s = net(b['q'], b['k'], b['v'], b['o'], b['tv'])
            loss = objective(obj, s, b)
            opt.zero_grad(); loss.backward(); opt.step()
    def score(idx):
        out = []
        with torch.no_grad():
            for a in range(0, len(idx), 512):
                b = g(idx[a:a + 512])
                out.append(net(b['q'], b['k'], b['v'], b['o'], b['tv']).cpu())
        return torch.cat(out).numpy()
    return score(te), score(tr)[:]


def main():
    T, meta = load()
    M = len(T['q'])
    eps = np.unique(meta['episode'])
    rng = np.random.default_rng(112805)
    fold = {e: i % 5 for i, e in enumerate(rng.permutation(eps))}
    fid = np.array([fold[e] for e in meta['episode']])
    cm, b = T['cm'].numpy(), T['benefit'].numpy()
    hist = meta['hist'] == 1
    out = {'owners': M, 'episodes': len(eps), 'candidates': int(cm.sum()), 'ceiling': {}, 'signals': {}, 'references': {}, 'existing_keys': {}}

    def evaluate(name, preds_te, preds_tr=None, store=None, mask=None):
        mk = cm if mask is None else mask
        res = {'all': spearman_rows(preds_te, b, mk), 'history': spearman_rows(preds_te[hist], b[hist], mk[hist])}
        if preds_tr is not None:
            res['train_fit'] = spearman_rows(preds_tr[0], b[preds_tr[1]], cm[preds_tr[1]])
        (store if store is not None else out['signals'])[name] = res
        print(name.ljust(22), {g_: {k_: round(v_, 3) for k_, v_ in r.items()} for g_, r in res.items()}, flush=True)

    # references (no training)
    for key in ('pooled', 'full', 'gumbel', 'readlin'):
        sgn = -1 if key in ('gumbel', 'readlin') else 1                     # credits are predicted loss changes
        evaluate(key if key in ('pooled', 'full') else key + '_credit_itself', sgn * T[key].nan_to_num(-1e9).numpy(), store=out['references'])
    evaluate('own_place', T['own'].numpy() + 1e-6 * rng.random(T['own'].shape), store=out['references'])
    evaluate('random', rng.random(b.shape), store=out['references'])
    # 3) the existing keys: within-owner rank correlation of the benefit with each part
    feats = {'logit_content': T['comp'][..., 0], 'logit_place': T['comp'][..., 1], 'logit_screen_kind': T['comp'][..., 2],
             'logit_frame_bias': T['comp'][..., 3], 'younger': -T['age'], 'own_place': T['own'] + 1e-6 * torch.rand(T['own'].shape),
             'lighting_unchanged': -T['ldist'], 'redundant_with_base': T['red']}
    for name, f in feats.items():
        fm = f.numpy()
        ok = cm & np.isfinite(fm)
        evaluate(name, np.where(ok, fm, -1e9), store=out['existing_keys'], mask=ok)   # redundancy: own-place candidates only
    redok = np.isfinite(T['red'].numpy()) & cm
    out['existing_keys']['benefit_by_redundancy'] = {q_: float(np.nanmean(b[redok & (T['red'].numpy() >= lo) & (T['red'].numpy() < hi)]))
                                                     for q_, (lo, hi) in {'cos<0.5': (-2, .5), '0.5-0.9': (.5, .9), '0.9-0.99': (.9, .99), '>=0.99': (.99, 2)}.items()}
    print('benefit by redundancy', out['existing_keys']['benefit_by_redundancy'], flush=True)
    # 1) the ceiling and 2) the signals, five folds by episode
    runs = [('ceiling', k_, 'supervised') for k_ in ('nsa_key', 'mlp_k', 'mlp_kv', 'mlp_kvo')] + \
           [('signals', 'nsa_key', o_) for o_ in ('exact', 'gumbel', 'clara', 'nsa')]
    for group, kind, obj in runs:
        pte, ptr_all = np.zeros(b.shape), []
        for f_ in range(5):
            tr = torch.from_numpy(np.nonzero(fid != f_)[0])
            te = torch.from_numpy(np.nonzero(fid == f_)[0])
            s_te, s_tr = fit(kind, obj, T, tr, te)
            pte[te.numpy()] = s_te
            if f_ == 0:
                ptr_all = (s_tr, tr.numpy())
        evaluate(f'{kind}:{obj}', pte, ptr_all, store=out[group])
        np.save(OUT / f'coarse_offline_pred_{kind}_{obj}.npy', pte)
    (OUT / 'coarse_offline.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
