"""Independent, CPU-only R56 audit; never updates experiment weights or outputs.

Exploratory matched control: Tier A's exact 400 selected roots, each last context
frame and first future's alive steps 4/8/12/16. Compare RGB, random and trained
patch embeddings, random/Raw final ViT, Spatial pre/post learned projector.
Repeat ridge fitting under original root split and disjoint episode seed split.
Same labels, samples, fp16 feature storage, trace-relative ridge as spatial_eval.
Report macro/per-class tile recall and mob AP/threshold PR beside micro/ROC-AUC.
This smaller panel is not a re-run of the complete Tier A dataset.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['EVAL_DEVICE'] = 'cpu'
os.environ.setdefault('TRITON_F32_DEFAULT', 'ieee')
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'artifacts/experiments/20261016_spatial_encoder'))
from d4mj.config import load_recipe
from d4mj.lewm import LeWMEncoder, LeWMProjector

OUT = ROOT / 'artifacts/eda/spatial_encoder_audit_v1'
SOURCE = ROOT / 'artifacts/experiments/20261016_spatial_encoder'


def ridge(x, y):
    x = torch.cat([x.double(), torch.ones(len(x), 1, dtype=torch.float64)], 1)
    a = x.T @ x
    a += .01 * torch.trace(a) / len(a) * torch.eye(len(a), dtype=a.dtype)
    return torch.linalg.solve(a, x.T @ y.double())


def apply(w, x):
    return (torch.cat([x.double(), torch.ones(len(x), 1, dtype=torch.float64)], 1) @ w).float()


def ranking_metrics(label, score):
    order = score.argsort(descending=True)
    ordered = score[order]
    positives = label[order].double().cumsum(0)
    # Evaluate only at the end of each tied-score group.
    end = torch.cat([ordered[1:] != ordered[:-1], torch.tensor([True])])
    tp = positives[end]
    seen = torch.arange(1, len(score)+1, dtype=torch.float64)[end]
    fp = seen - tp
    npos, nneg = int(label.sum()), int((~label).sum())
    dtp = tp - torch.cat([torch.zeros(1, dtype=torch.float64), tp[:-1]])
    ap = ((tp / seen) * dtp).sum() / npos
    auc = torch.trapezoid(torch.cat([torch.zeros(1), tp / npos]), torch.cat([torch.zeros(1), fp / nneg]))
    return float(auc), float(ap)


def evaluate(features, vis, masks):
    z = features.half().float()  # identical quantization across compared states
    y = vis[:, :1071].reshape(-1, 63, 17).argmax(-1)
    mob = vis[:, 1071:1512].reshape(-1, 63, 7)[..., :2] > 0
    hud = (vis[:, 1512:1516].float() * 9).round() / 9
    result = {}
    for name, (fit, test) in masks.items():
        xf, xt = z[fit, :63].flatten(0, 1), z[test, :63].flatten(0, 1)
        yf, yt = y[fit].flatten(), y[test].flatten()
        # This panel has <400k fit cells, so no cap/subsampling is necessary.
        w = ridge(xf, F.one_hot(yf, 17).float())
        yp = apply(w, xt).argmax(-1)
        support = torch.bincount(yt, minlength=17)
        hits = torch.bincount(yt[yp == yt], minlength=17)
        recall = hits.float() / support.clamp_min(1)
        correct_by_cell = (yp == yt).view(-1, 63)
        visible_cells = torch.arange(63) != 31
        row = dict(frames_fit=int(fit.sum()), frames_test=int(test.sum()),
                   tile_acc=float((yp == yt).float().mean()),
                   tile_acc_excluding_player=float(correct_by_cell[:, visible_cells].float().mean()),
                   tile_acc_player_cell=float(correct_by_cell[:, 31].float().mean()),
                   tile_macro_recall_present=float(recall[support > 0].mean()),
                   tile_test_support=support.tolist(), tile_fit_support=torch.bincount(yf, minlength=17).tolist(),
                   tile_recall=[float(recall[i]) if support[i] else None for i in range(17)])
        for ch, nm in enumerate(('zombie', 'cow')):
            mf, mt = mob[fit, :, ch].flatten(), mob[test, :, ch].flatten()
            w = ridge(xf, mf.float()[:, None])
            sf, st = apply(w, xf)[:, 0], apply(w, xt)[:, 0]
            threshold = float(sf.sort(descending=True).values[max(int(mf.sum()) - 1, 0)])
            pred = st >= threshold
            tp = int((pred & mt).sum())
            roc, ap = ranking_metrics(mt, st)
            ranks = torch.empty(len(st))
            ranks[st.argsort()] = torch.arange(1, len(st)+1, dtype=torch.float32)
            ordinal_auc = float((ranks[mt].sum() - mt.sum() * (mt.sum()+1)/2) / (mt.sum() * (~mt).sum()))
            row[nm] = dict(roc_auc=roc,
                           roc_auc_original_ordinal_ties=ordinal_auc,
                           average_precision=ap,
                           test_prevalence=float(mt.float().mean()), test_positives=int(mt.sum()),
                           fit_rate_threshold=threshold, precision=tp / max(int(pred.sum()), 1),
                           recall=tp / max(int(mt.sum()), 1), read_rate=float(pred.float().mean()))
        wh = ridge(z[fit, 63:].flatten(1), hud[fit])
        ph = apply(wh, z[test, 63:].flatten(1))
        row['hud_r2'] = (1 - (ph - hud[test]).square().mean(0) / hud[test].var(0).clamp_min(1e-9)).tolist()
        result[name] = row
    return result


@torch.no_grad()
def represent(enc, frames, projector=None, final=True):
    accum = {k: [] for k in (('embed', 'layer0', 'final') if final else ('embed', 'layer0'))}
    if projector is not None:
        accum['projected'] = []
    for i in range(0, len(frames), 64):
        px = frames[i:i+64].permute(0, 3, 1, 2).float() / 255
        px = (px - enc.pixel_mean) / enc.pixel_std
        bb = enc.backbone
        c = bb.embeddings.patch_embeddings(px)
        x = torch.cat([bb.embeddings.cls_token.expand(len(c), -1, -1), c], 1)
        x = bb.embeddings.dropout(x + bb.embeddings.interpolate_pos_encoding(x, 63, 63))
        accum['embed'].append(F.layer_norm(c.float(), (192,)).half())
        accum['layer0'].append(F.layer_norm(x[:, 1:].float(), (192,)).half())
        if final:
            for layer in bb.layers:
                x = layer(x, None)
            t = bb.layernorm(x)[:, 1:].float()
            accum['final'].append(F.layer_norm(t, (192,)).half())
            if projector is not None:
                accum['projected'].append(projector(t.flatten(0, 1)).reshape(t.shape).half())
    return {k: torch.cat(v) for k, v in accum.items()}


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    roots = []
    files = sorted((ROOT / 'artifacts/eda/diagnosis_futures_v1').glob('seed-*.pt'))
    for file in files:
        rows = torch.load(file, map_location='cpu', mmap=True, weights_only=False)
        for r in rows:
            alive = int((~r['future_dead'][0]).long().cumprod(0).sum())
            times = [t for t in (4, 8, 12, 16) if t <= alive]
            roots.append(dict(seed=r['seed'], step=r['step'],
                              frames=torch.cat([r['context'][-1:], r['future_frames'][0, [t-1 for t in times]]]).clone(),
                              vis=torch.cat([r['root_visible'][None], r['future_visible'][0, [t-1 for t in times]]]).clone(),
                              future_visible=r['future_visible'].clone(), future_dead=r['future_dead'].clone(),
                              context=r['context'].clone()))
    pick = torch.randperm(len(roots), generator=torch.Generator().manual_seed(20261070))[:400].tolist()
    frames = torch.cat([roots[i]['frames'] for i in pick])
    vis = torch.cat([roots[i]['vis'] for i in pick])
    rid = torch.tensor([j for j, i in enumerate(pick) for _ in roots[i]['frames']])
    episode = torch.tensor([roots[i]['seed'] for i in pick for _ in roots[i]['frames']])
    unique = sorted(set(episode.tolist()))
    perm = torch.randperm(len(unique), generator=torch.Generator().manual_seed(20261071)).tolist()
    fit_seeds = {unique[i] for i in perm[:int(.7 * len(unique))]}
    episode_fit = torch.tensor([int(s) in fit_seeds for s in episode])
    masks = {'original_root_split': (rid < 280, rid >= 280),
             'episode_disjoint': (episode_fit, ~episode_fit)}
    fit_root_seeds = {roots[i]['seed'] for i in pick[:280]}
    test_root_seeds = {roots[i]['seed'] for i in pick[280:]}
    counts = dict(tile_fit=torch.zeros(17, dtype=torch.long), tile_test=torch.zeros(17, dtype=torch.long),
                  mob_fit=torch.zeros(2, dtype=torch.long), mob_test=torch.zeros(2, dtype=torch.long))
    frame_counts = {'fit': 0, 'test': 0}
    persistence = {'terrain_equal': 0, 'mob_changed_included': 0, 'source_player_included': 0}
    for j, i in enumerate(pick):
        r = roots[i]
        part = 'fit' if j < 280 else 'test'
        for f in range(5):
            alive = int((~r['future_dead'][f]).long().cumprod(0).sum())
            vv = torch.cat([r['vis'][:1], r['future_visible'][f, :alive]])
            tt = vv[:, :1071].reshape(-1, 63, 17).argmax(-1)
            mm = vv[:, 1071:1512].reshape(-1, 63, 7) > 0
            frame_counts[part] += len(vv)
            counts['tile_' + part] += torch.bincount(tt.flatten(), minlength=17)
            counts['mob_' + part] += mm[..., :2].sum((0, 1))
            if part == 'test':
                for a, b, ma, mb in zip(tt[:-1], tt[1:], mm[:-1], mm[1:]):
                    best = None
                    for dr, dc in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
                        src = torch.full((63,), -1, dtype=torch.long)
                        for cell in range(63):
                            row, col = divmod(cell, 9)
                            if 0 <= row+dr < 7 and 0 <= col+dc < 9:
                                src[cell] = (row+dr)*9+col+dc
                        ok = src >= 0
                        err = float((b[ok] != a[src[ok]]).float().mean())
                        if best is None or err < best[0]:
                            best = (err, src, ok)
                    _, src, ok = best
                    same = ok & (b == a[src.clamp_min(0)])
                    same[31] = False
                    persistence['terrain_equal'] += int(same.sum())
                    persistence['mob_changed_included'] += int((same & (mb != ma[src.clamp_min(0)]).any(-1)).sum())
                    persistence['source_player_included'] += int((same & (src == 31)).sum())
    result = dict(protocol=__doc__, torch_version=torch.__version__, device='cpu', threads=4,
                  dataset_roots=len(roots), dataset_episode_seeds=len({r['seed'] for r in roots}),
                  selected_root_indices=pick, frames=len(frames),
                  split=dict(fit_roots=280,test_roots=120,fit_seeds=len(fit_root_seeds),test_seeds=len(test_root_seeds),
                             overlapping_seeds=len(fit_root_seeds & test_root_seeds),
                             test_roots_with_fit_seed=sum(roots[i]['seed'] in fit_root_seeds for i in pick[280:]),
                             episode_control_fit_seeds=sorted(fit_seeds),episode_control_test_seeds=sorted(set(unique)-fit_seeds)),
                  full_tierA_frame_counts=frame_counts,full_tierA_class_counts={k:v.tolist() for k,v in counts.items()},
                  full_tierA_test_persistence_mask=persistence,
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           [Path(__file__), SOURCE/'spatial_eval.py', SOURCE/'spatial_encoder.py', SOURCE/'tierb_eval.py', ROOT/'d4mj/lewm.py']},
                  features={})
    def record(name, z):
        result['features'][name] = evaluate(z, vis, masks)
        result['elapsed_seconds'] = time.time() - started
        (OUT/'controls_v2.json').write_text(json.dumps(result, indent=2))
        print(json.dumps({'feature': name, 'seconds': round(result['elapsed_seconds'],1),
                          'metrics': {k:dict(tile_acc=v['tile_acc'],macro_recall=v['tile_macro_recall_present'],
                                            zombie_auc=v['zombie']['roc_auc'],cow_auc=v['cow']['roc_auc'])
                                      for k,v in result['features'][name].items()}}), flush=True)
    # RGB has 147 rather than 192 features, so its probe has fewer coefficients.
    rgb = frames.reshape(-1,9,7,9,7,3).permute(0,1,3,2,4,5).reshape(-1,81,147).float()/255
    record('rgb147', rgb)
    del rgb
    config = load_recipe(ROOT/'d4mj/recipes/lewm_mamba_raw.json')
    torch.manual_seed(20260731)
    enc = LeWMEncoder(config).cpu().eval()
    for key, z in represent(enc, frames).items():
        record('untrained_'+key, z)
    for seed in (20260732, 20260733):
        torch.manual_seed(seed)
        random_enc = LeWMEncoder(config).cpu().eval()
        record('untrained_embed_seed'+str(seed), represent(random_enc, frames, final=False)['embed'])
        del random_enc
    ck = torch.load(ROOT/'artifacts/lewm_m4_canonical/raw/joint/step-010000.pt', map_location='cpu', weights_only=False, mmap=True)
    enc.load_state_dict(ck['modules']['encoder'])
    projection = enc.backbone.embeddings.patch_embeddings.projection.weight.detach().flatten(1)
    sv = torch.linalg.svdvals(projection)
    result['raw_patch_embedding_rank'] = dict(shape=list(projection.shape),rank=int(torch.linalg.matrix_rank(projection)),
                                            min_singular=float(sv.min()),max_singular=float(sv.max()))
    for key, z in represent(enc, frames).items():
        record('raw10k_'+key, z)
    del ck
    ck = torch.load(ROOT/'artifacts/eda/spatial_encoder_v1/mop_sig_s1/step-002000.pt',map_location='cpu',weights_only=False,mmap=True)
    enc.load_state_dict(ck['encoder'])
    proj = LeWMProjector(192, config.encoder).eval()
    proj.load_state_dict(ck['patch_proj'])
    for key, z in represent(enc, frames, proj).items():
        if key in ('final','projected'):
            record('spatial2k_'+key, z)
    print('complete', OUT/'controls_v2.json', flush=True)


if __name__ == '__main__':
    main()
