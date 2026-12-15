"""Independent, CPU-only content-preserving R34 control. No training or Claude edits.

Design is saved in the contract before encoding/inference. Six matched inputs:
fresh, original exact-visible rebuild, player-corrected rebuild, all-visible-
semantics-corrected rebuild, strict pixel-identity copies, and recontextualized
semantic-corrected patch embeddings. Primary age=14, same observations/actions/
noise/model per comparison; two frozen PI seeds. Up to176 evaluation windows:
128 zombie-bearing,32 other consequence changes,16 remaining, fixed random order.
Selection uses exact evaluation facts, never model scores. Full per-window rows
allow episode-cluster intervals; completed inference batches resume atomically.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['TRITON_F32_DEFAULT'] = 'ieee'
import sys, json, hashlib, time, dataclasses
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / '20261012_oracle'))
sys.path.insert(0, str(HERE))
import recontext_stale as RC
import pi_model as PI
import direct_model as DM
import transport_ic_train as IC
import rep_layers as RL
import transport_stage2 as S2
from d4mj.checkpoint import read_lewm_bundle
from d4mj.config import config_from_dict
from d4mj.lewm import LeWMEncoder

OUT = ROOT / 'artifacts/eda/whiteboard'
PREFIX = OUT / 'independent_stale_oracle_cpu'
ARMS = ('fresh', 'original', 'player_fixed', 'semantic_fixed', 'pixel_identical', 'semantic_recontext')
SHIFTS = RL.SHIFTS
DIR = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0))
SOLID = {1, 3, 4, 5, 8, 9, 10, 11, 12, 15, 16}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def atomic_json(p, obj):
    q = Path(str(p) + '.tmp')
    q.write_text(json.dumps(obj, indent=2) + '\n'); q.replace(p)

def exact_scroll(vis, action):
    """Source-derived evaluation oracle; movement precedes mob update."""
    tile = vis[:1071].reshape(63, 17).argmax(-1)
    mob = vis[1071:1512].reshape(63, 7)
    if 1 <= action <= 4 and not bool(vis[1520]):
        dr, dc = DIR[action]; target = (3 + dr) * 9 + 4 + dc
        if (int(tile[target]) not in SOLID and not bool(mob[target, :3].any())) or int(tile[target]) == 14:
            return SHIFTS.index((dr, dc))
    return 0

def descriptors(vis):
    """Visible content only; renderer light is checked at HUD, not map appearance."""
    d = torch.zeros(len(vis), 81, 36)
    d[:, :63, 0] = vis[:, :1071].reshape(-1, 63, 17).argmax(-1)
    d[:, :63, 1:8] = vis[:, 1071:1512].reshape(-1, 63, 7)
    d[:, 31, 8] = 1
    d[:, 31, 9:14] = vis[:, 1516:1521]
    d[:, 63:, 14:] = vis[:, None, 1512:1534]
    return d

def mapped_source(scroll):
    dr, dc = SHIFTS[scroll]
    idx = torch.arange(81)
    for x in range(63):
        r, c = divmod(x, 9)
        idx[x] = (r + dr) * 9 + c + dc if 0 <= r + dr < 7 and 0 <= c + dc < 9 else 0
    return idx

def transforms(vis, frames, actions):
    tile, mob, hud, face = RC.facts(vis)
    old = RC.transitions(tile, mob, hud, face, frames)
    mismatch = sum(t['scroll'] != exact_scroll(vis[j], int(actions[j])) for j, t in enumerate(old))
    # Camera-ambiguous windows are excluded, so original and fixed arms share all assignments.
    for t in old:
        idx = mapped_source(t['scroll'])
        for a, b in t['swaps']:
            idx[[a, b]] = idx[[b, a]]
        t['mapped'] = idx
    return old, mismatch

def contexts(fresh, c, pixels, desc, trans, enc):
    result = {'fresh': fresh}
    meta = {}
    for arm in ARMS[1:-1]:
        of = torch.arange(16)[:, None].expand(16, 81).clone()
        oc = torch.arange(81)[None].expand(16, 81).clone()
        z = fresh.clone()
        bad, aged, moved, retained = 0, 0, 0, 0
        for j in range(1, 15):
            t = trans[j - 1]; ix = t['mapped']
            tf, tc = of[j - 1, ix], oc[j - 1, ix]
            cpdesc = desc[tf, tc]
            refresh = t['changed'].clone()
            if arm == 'player_fixed':
                refresh |= (cpdesc[:, 8:14] != desc[j, :, 8:14]).any(-1)
            elif arm == 'semantic_fixed':
                refresh |= (cpdesc != desc[j]).any(-1)
            elif arm == 'pixel_identical':
                refresh |= (pixels[tf, tc] != pixels[j]).any(-1)
            of[j] = torch.where(refresh, j, tf)
            oc[j] = torch.where(refresh, torch.arange(81), tc)
            z[j] = fresh[of[j], oc[j]]
            actual = desc[of[j], oc[j]]
            bad += int((actual != desc[j]).any(-1).sum())
            aged += int((of[j, :63] < j).sum())
            moved += int(((of[j, :63] < j) & (oc[j, :63] != torch.arange(63))).sum())
            retained += int((~refresh[:63]).sum())
            if arm == 'semantic_fixed':
                assert torch.equal(actual, desc[j]), (arm, j)
            if arm == 'pixel_identical':
                assert torch.equal(pixels[of[j], oc[j]], pixels[j]), (arm, j)
        result[arm] = z
        meta[arm] = {'semantic_bad_cells_span': bad, 'aged_map_cells_span': aged,
                     'aged_cross_position_cells_span': moved, 'copied_map_cells_span': retained,
                     'map_cells_span': 14 * 63}
        if arm == 'semantic_fixed':
            aged_c = c[of[1:15], oc[1:15]]
            result['semantic_recontext'] = torch.cat([fresh[:1], encode_context(enc, aged_c), fresh[15:]], 0)
    return result, meta

@torch.no_grad()
def content(enc, frames):
    px = frames.permute(0, 3, 1, 2).float() / 255
    return enc.backbone.embeddings.patch_embeddings((px - enc.pixel_mean) / enc.pixel_std)

@torch.no_grad()
def encode_context(enc, c):
    bb = enc.backbone; emb = bb.embeddings
    x = torch.cat([emb.cls_token.expand(len(c), -1, -1), c], 1)
    x = emb.dropout(x + emb.interpolate_pos_encoding(x, 63, 63))
    for layer in bb.layers:
        x = layer(x, None)
    return F.layer_norm(bb.layernorm(x)[:, 1:].float(), (192,))

def select_windows():
    roots = [r for f in sorted((ROOT / 'artifacts/eda/diagnosis_futures_v1').glob('seed-*.pt'))
             for r in torch.load(f, map_location='cpu', weights_only=False, mmap=True)]
    picks = torch.randperm(len(roots), generator=torch.Generator().manual_seed(20261028))[:240].tolist()
    records = []; excluded = 0
    for ri in picks:
        r = roots[ri]
        for k in range(5):
            if bool(r['future_dead'][k][:15].any()): continue
            frames = torch.cat([r['context'][-1:], r['future_frames'][k][:15]])
            vis = torch.cat([r['root_visible'][None], r['future_visible'][k][:15]]).float()
            actions = F.pad(r['future_actions'][:15], (0, 1))
            tr, mismatch = transforms(vis, frames, actions)
            if mismatch:
                excluded += 1; continue
            prev = tr[14]['lay_prev']
            zs = [x for x in range(63) if x in RC.INTERIOR and x != 31 and prev[x, 0] == 1 and RC.dist(x) <= 4]
            tile = vis[:, :1071].reshape(16, 63, 17).argmax(-1)
            next_idx = mapped_source(tr[14]['scroll'])
            edits = [x for x in range(63) if not bool(PI.entering_mask()[tr[14]['scroll'], x]) and x != 31
                     and tile[15, x] != tile[14, next_idx[x]] and not bool(vis[15, 1071:1512].reshape(63, 7)[x].any())]
            hit = bool(vis[15, 1512] < vis[14, 1512])
            records.append({'root': ri, 'episode': r['seed'], 'step': r['step'], 'fan': k,
                            'frames': frames, 'vis': vis, 'actions': actions, 'trans': tr,
                            'zombies': zs, 'edits': edits, 'health_drop': hit})
    order = torch.randperm(len(records), generator=torch.Generator().manual_seed(2026101501)).tolist()
    z = [i for i in order if records[i]['zombies']][:128]
    e = [i for i in order if not records[i]['zombies'] and (records[i]['edits'] or records[i]['health_drop'])][:32]
    n = [i for i in order if not records[i]['zombies'] and not records[i]['edits'] and not records[i]['health_drop']][:16]
    take = z + e + n
    return [records[i] for i in take], {'eligible_windows': len(records), 'excluded_camera_windows': excluded,
                                       'selected_zombie': len(z), 'selected_other_consequence': len(e), 'selected_null': len(n)}

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(False)
    contract_path = Path(str(PREFIX) + '_contract.json')
    contract = {'design': __doc__, 'source_sha256': sha(__file__), 'age': 14, 'arms': ARMS, 'cpu_threads': 4,
                'selection_seed': 2026101501, 'cohort_seed': 20261028,
                'primary_metrics': ['paired toward-player chance probability', 'real terrain edit feature error'],
                'controls': 'No physical visible descriptor mismatches in semantic_fixed; exact patch pixels in pixel_identical. Fresh/player/original/semantic/pixel/recontext share model/actions/noise.',
                'precision': 'CPU FP32 reference scan; not bit-equivalent to original CUDA BF16; comparisons are paired within CPU.',
                'evaluation_only_oracle': 'Movement rules plus exact visible fields; no training, simulator labels never enter learning.',
                'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in [HERE/'recontext_stale.py', HERE/'pi_model.py', HERE/'stale_context.py']}}
    if contract_path.exists():
        assert json.loads(contract_path.read_text()) == json.loads(json.dumps(contract))
    else:
        atomic_json(contract_path, contract)
    cache_path = Path(str(PREFIX) + '_inputs.pt')
    if cache_path.exists():
        cache = torch.load(cache_path, map_location='cpu', weights_only=False)
        assert cache['source_sha256'] == contract['source_sha256']
        records, preparation = cache['records'], cache['preparation']
    else:
        records, preparation = select_windows()
        print(json.dumps({'selection': preparation}), flush=True)
        import teval
        payload = read_lewm_bundle(teval.ENCODERS['raw'])
        enc = LeWMEncoder(config_from_dict(payload['config'])).cpu().eval()
        enc.load_state_dict(payload['modules']['encoder'])
        for i, p in enumerate(records):
            c = content(enc, p['frames']); fresh = encode_context(enc, c)
            if i == 0:
                expected = F.layer_norm(enc._hidden(p['frames'][:, None])[2].float(), (192,))
                preparation['encoder_factorization_maxabs'] = float((expected - fresh).abs().max())
                assert preparation['encoder_factorization_maxabs'] < 1e-4
            pixels = RC.to_patches(p['frames'])
            p['contexts'], p['content_checks'] = contexts(fresh, c, pixels, descriptors(p['vis']), p['trans'], enc)
            p['target'] = fresh[15]
            p['gate_labels'] = p['trans'][14]['changed'][:63].clone()
            p['gate_labels'][31] = False
            p['gate_labels'][PI.entering_mask()[p['trans'][14]['scroll'], :63]] = False
            del p['frames'], p['vis']
            if i % 32 == 0: print(json.dumps({'prepared': i + 1}), flush=True)
        q = Path(str(cache_path)+'.tmp')
        torch.save({'source_sha256': contract['source_sha256'], 'records': records, 'preparation': preparation}, q); q.replace(cache_path)
        del enc
    state_path = Path(str(PREFIX) + '_rows.json')
    state = json.loads(state_path.read_text()) if state_path.exists() else {'source_sha256': contract['source_sha256'], 'preparation': preparation, 'rows': []}
    assert state['source_sha256'] == contract['source_sha256']
    done = {(x['seed'], x['index'], x['arm']) for x in state['rows']}
    noise = DM.draw_noise((len(records), 16), torch.Generator().manual_seed(2026101502))[0]
    pair_index = {p: i for i, p in enumerate(IC.PAIRS)}
    started = time.monotonic()
    for seed in (1, 2):
        world = PI.PIWorld().cpu().eval()
        world.load_state_dict(torch.load(RC.T / f'pi_seed{seed}/pi_u3000.pt', map_location='cpu', weights_only=False)['world'])
        for layer in world.layers:
            layer.mix.settings = dataclasses.replace(layer.mix.settings, backend='reference')
        for s0 in range(0, len(records), 8):
            batch = records[s0:s0+8]
            actions = torch.stack([p['actions'] for p in batch])
            for arm in ARMS:
                if all((seed, s0+i, arm) in done for i in range(len(batch))): continue
                x = torch.stack([p['contexts'][arm] for p in batch])
                belief, ha = world.backbone_full(x, actions)
                _, gen, gate, _, scroll = world.afterstate_parts(x, actions, belief, ha)
                logits = world.completion.propose(world.completion.trunk(belief, noise[s0:s0+len(batch)]))
                logits = logits.float().masked_fill(~world.completion.valid, -torch.inf)
                prob = torch.sigmoid(IC.pair_prior_logit(logits[:, 14:15]))[:, 0]
                assert torch.isfinite(belief).all() and torch.isfinite(gen).all()
                for i, p in enumerate(batch):
                    if (seed, s0+i, arm) in done: continue
                    toward = []
                    for src in p['zombies']:
                        val = 0.
                        for dst in (src-9, src+9, src-1, src+1):
                            pair = (min(src,dst),max(src,dst))
                            if pair in pair_index and RC.dist(dst) < RC.dist(src): val += float(prob[i, pair_index[pair]])
                        toward.append(val)
                    err = (F.layer_norm(gen[i, 14, p['edits']], (192,)) - p['target'][p['edits']]).norm(dim=-1) if p['edits'] else torch.tensor([])
                    row = {'seed': seed, 'index': s0+i, 'episode': p['episode'], 'root': p['root'], 'step': p['step'], 'fan': p['fan'], 'arm': arm,
                           'toward': toward, 'edit_errors': err.tolist(), 'health_score': float(torch.sigmoid(gate[i,14,63])), 'health_drop': p['health_drop'],
                           'scroll_correct': int(scroll[i,14].argmax()) == p['trans'][14]['scroll'],
                           'next_scroll': p['trans'][14]['scroll'], 'past_scrolls': sum(t['scroll'] != 0 for t in p['trans'][:14])}
                    state['rows'].append(row); done.add((seed,s0+i,arm))
            atomic_json(state_path, state)
            print(json.dumps({'seed': seed, 'windows_done': s0+len(batch), 'windows':len(records), 'seconds':round(time.monotonic()-started,1)}),flush=True)
        del world
    atomic_json(Path(str(PREFIX)+'_complete.json'), {'complete':True,'rows':len(state['rows']),'windows':len(records),'source_sha256':contract['source_sha256']})

if __name__ == '__main__':
    main()
