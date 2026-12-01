"""Vector-HaSH (Chandra, Sharma, Chaudhuri & Fiete, Nature 2025; FieteLab/multiregion-brain-model, src/VectorHaSH)
fine-tuned into P1.5 beside World-T3 (20261128_t3_finetune). The user (11-28): write HaSH, Codex reviews, then both
run overnight. Design: Codex's review of 11-28 (address, value, recognition-based admission, unit weights). Settings
and sources: config.yaml. Plan: PLAN.md.

**The memory, as Vector-HaSH builds it:**
- a fixed scaffold: grid state g of a place -> hippocampal state h = ReLU(W_hg g - theta), W_hg sparse Gaussian
  (gamma 0.1), Nh 2,048;
- sensory content bound to the scaffold by the iterative pseudoinverse (pseudotrain_3d_iterative_step,
  theta0 = I / eps^2): the least-squares map W from h to the stored pattern, updated online, no outer-loop learning;
- recall at a place: s_hat = W^T h(place).
Nothing in it is trained by the world's loss; the world learns to use the recall (the injection below), as a
hippocampus serves a cortex.

**Adapted to our architecture, and why** (config.yaml, PLAN.md):
- the place of a world cell seen at screen cell c from a frame: decision 6's learned code, theta_frame + psi[c]
  (Codex), its grid layer the code's own [cos, sin] embedding (HaSH's is one-hot module phases); theta set to give the
  original scaffold's sparsity (scaffold check);
- per world cell (62 per frame) the stored pattern is the clean coarse latent (16), observed every frame. Codex's
  review of e8ba251f: with the fine latent zero-filled where the eye did not look, every such admitted write drew the
  fine recall toward zero (0.9999 -> 0.125 after seven); the first fine-tune is coarse-only, and fine channels will
  update only where observed;
- which cells a frame writes: up to the budget, those whose content the memory recalls worst at their address, in the
  world's metric: HaSH's recognition signal ("recall" against "new memory creation") in its spatial form (Codex),
  unit weight (Codex). HaSH itself writes every observation; the budget is checked against that on true blocks;
- the recall reaches the denoiser as the T3 run's injection (World-T3 Eq. 6, one gated projection per layer): world
  cell tokens their cell's recall, glimpse tokens the recall of the cell they show;
- a frame's recall is read before its own write (frames <= t - 1), the chunk's prefix frames keep the recall they had
  as new frames (carried), every new frame is written once.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261128_hash_finetune.hash scaffold | parity | smoke | cost | train | eval <ckpt|start> <label>
"""
import importlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
HM = importlib.import_module('artifacts.experiments.20261128_memory_fit.memory')
C, AU, TP, PL, W, D, M, TR, PR, DEV, N, G = T3.C, T3.AU, T3.TP, T3.PL, T3.W, T3.D, T3.M, T3.TR, T3.PR, T3.DEV, T3.N, T3.G
NT, MAP, KR, KC, CTX_P, LEVELS = T3.NT, T3.MAP, T3.KR, T3.KC, T3.CTX_P, T3.LEVELS
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = yaml.safe_load((HERE / 'config.yaml').read_text())
OUT = HERE / 'run'
DV = 16                           # a stored cell: its clean coarse latent (coarse-only first fine-tune, Codex)


# ---------------------------------------------------------------- the memory

class Inject(nn.Module):
    """One layer's read-in (the T3 run's World-T3 Eq. 6): gamma (.) W_out r, gamma from zero."""

    def __init__(self, width):
        super().__init__()
        self.out = nn.Linear(DV, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(width))


class HaSH(nn.Module):
    def __init__(self, den, parts, threshold=None):
        super().__init__()
        sc, mm = CFG['scaffold'], CFG['memory']
        self.Nh, self.eps2, self.K = sc['hippocampal_units'], mm['epsilon'] ** 2, mm['admit_per_frame']
        assert mm['write_weight'] == 1.0
        code, calib = parts['code'], parts['calib']
        self.register_buffer('Wc', code.W.detach().float().clone())        # frozen (Codex): the frame's phases W pos
        self.register_buffer('psi', code.psi.detach().float().clone())     # the camera's learned offset per screen cell
        cells = torch.nonzero(calib.world.cpu())[:, 0]
        self.register_buffer('cells', cells)                               # the 62 world cells of the screen
        w_of = torch.full((N,), -1, dtype=torch.long)
        w_of[cells] = torch.arange(len(cells))
        self.register_buffer('w_of', w_of)
        g = torch.Generator().manual_seed(sc['seed'])
        n_in = 2 * self.Wc.shape[0]
        whg = torch.randn(self.Nh, n_in, generator=g) * (torch.rand(self.Nh, n_in, generator=g) < sc['connectivity'])
        self.register_buffer('Whg', whg)
        self.thr = sc['threshold'] if threshold is None else threshold
        self.banks = nn.ModuleList([Inject(den.W) for _ in den.blocks])
        self.run = None

    @property
    def nW(self):
        return len(self.cells)

    def pre(self, pos):
        """pos [B, 2] (cells since the episode's first frame) -> the hippocampal drive of the frame's world cells [B, nW, Nh]."""
        th = pos.float() @ self.Wc.T
        a = th[:, None, :] + self.psi[self.cells][None]
        return torch.cat([a.cos(), a.sin()], -1) @ self.Whg.T

    def code(self, pos):
        """(idx, val) [B, nW, S] of every active hippocampal unit (S: the frame's largest active count, nothing pruned)."""
        h = torch.relu(self.pre(pos) - self.thr)
        S = max(int((h > 0).sum(-1).max()), 1)
        val, idx = h.topk(S, -1)
        return idx, val

    @staticmethod
    def recall(Wm, idx, val):
        """s_hat = W^T h for every (lane, cell): Wm [B, Nh, dv], idx / val [B, n, S] -> [B, n, dv]."""
        rows = Wm.gather(1, idx.flatten(1)[..., None].expand(-1, -1, Wm.shape[-1])).unflatten(1, idx.shape[1:])
        return (rows * val[..., None]).sum(2)

    def write(self, Wm, Pm, idx, val, s, r, top, lane_ok):
        """HaSH's pseudoinverse step for the admitted cells `top` [B, k] of every lane at once (unit weights): with
        H their place codes, K = H P H^T + I, U = P H^T L^-T, W += U L^-1 (S - H W), P -= U U^T (the block form of the
        rank-one recursion; order-free). P is kept and updated in fp64: a fresh memory starts at P = I / eps^2 = 1e4 I
        and the update cancels (fp32: recall off by 1.6e-3 against the fp64 recursion on a new episode, parity 11-28;
        Codex found the same in the starting covariance product); W in fp32. In place on Wm, Pm. Lanes with lane_ok
        False write nothing."""
        B, Nh = Pm.shape[:2]
        k, S = top.shape[1], idx.shape[-1]
        g_ = lambda z, d: z.gather(1, top[..., None].expand(-1, -1, d))
        Hi, Hv = g_(idx, S), g_(val, S) * lane_ok[:, None, None]
        Sa, Ra = g_(s, s.shape[-1]), g_(r, s.shape[-1])
        cols = Pm.gather(2, Hi.flatten(1)[:, None, :].expand(-1, Nh, -1))                          # [B, Nh, k S]
        PH = (cols * Hv.flatten(1)[:, None, :].double()).unflatten(-1, (k, S)).sum(-1)              # [B, Nh, k] fp64
        HPH = (PH.gather(1, Hi.flatten(1)[..., None].expand(-1, -1, k)).unflatten(1, (k, S)) * Hv.double()[..., None]).sum(2)
        K = 0.5 * (HPH + HPH.mT) + torch.eye(k, device=DEV, dtype=torch.float64)
        Lo, info = torch.linalg.cholesky_ex(K)
        if bool(info.any()):
            raise FloatingPointError('HaSH innovation not positive definite')
        U = torch.linalg.solve_triangular(Lo, PH.mT, upper=False).mT                              # [B, Nh, k] fp64
        R = torch.linalg.solve_triangular(Lo, ((Sa - Ra) * lane_ok[:, None, None]).double(), upper=False)
        Wm.baddbmm_(U.float(), R.float())
        Pm.baddbmm_(U, U.mT, alpha=-1.0)
        Pm.copy_(0.5 * (Pm + Pm.mT))

    def values(self, x0, fix):
        """The stored pattern of every world cell of every frame [B, L, nW, DV]: its clean coarse latent, detached."""
        return x0[0].float()[:, :, self.cells]

    def tokens(self, r, fix):
        """World-cell recalls [B, L, nW, DV] -> per percept token [B, L, NT, DV]: a world cell's token its recall, a
        glimpse token the recall of the cell it shows, the HUD, the agent's cell and lighting nothing."""
        B, L = r.shape[:2]
        r81 = torch.zeros(B, L, N, DV, device=DEV)
        r81[:, :, self.cells] = r
        gl = r81.gather(2, M.window(fix)[..., None].expand(-1, -1, -1, DV))
        return torch.cat([r81, gl, torch.zeros(B, L, 1, DV, device=DEV)], 2)

    def empty(self, n, dv=DV):
        return {'W': torch.zeros(n, self.Nh, dv, device=DEV),
                'P': (torch.eye(self.Nh, device=DEV, dtype=torch.float64) / self.eps2).expand(n, -1, -1).contiguous(),
                'uid': torch.full((n,), -1, dtype=torch.long, device=DEV),
                'pend_r': torch.zeros(n, CTX_P, self.nW, dv, device=DEV)}

    @torch.no_grad()
    def chunk(self, s_all, pos, uid, valid, state, src=None, replay=None, admit=None, first=CTX_P, carry_prefix=True):
        """The memory over a chunk, in place on `state` (views of the streams' state): frames < first keep the carried
        recall; every frame t >= first is recalled at its world cells (before its own write), then writes its admitted
        cells. s_all [B, L, nW, dv] the patterns; src: the lanes whose memory a foreign read uses; replay [B, L, k]
        admitted cells to reuse (checks); admit: override the per-frame budget. Returns (recall, foreign recall, admitted)."""
        B, L = uid.shape
        dv = s_all.shape[-1]
        k = min(admit or self.K, self.nW)
        reads = torch.zeros(B, L, self.nW, dv, device=DEV)
        if carry_prefix:
            reads[:, :first] = state['pend_r']
        fr = torch.zeros_like(reads) if src is not None else None
        tops = torch.zeros(B, L, k, dtype=torch.long, device=DEV)
        Wm, Pm, suid = state['W'], state['P'], state['uid']
        eye = torch.eye(self.Nh, device=DEV, dtype=torch.float64) / self.eps2
        for t in range(first, L):
            ok = valid[:, t]
            new = ok & (uid[:, t] != suid)
            if bool(new.any()):
                Wm[new] = 0.0
                Pm[new] = eye
                suid[new] = uid[new, t]
            idx, val = self.code(pos[:, t])
            r = self.recall(Wm, idx, val) * ok[:, None, None]
            reads[:, t] = r
            if src is not None:
                fr[:, t] = self.recall(Wm[src], idx, val) * ok[:, None, None]
            s = s_all[:, t]
            if replay is not None:
                top = replay[:, t]
            else:                                                        # recognition: the worst-recalled cells first
                top = ((s - r) ** 2).sum(-1).topk(k, -1).indices
            tops[:, t] = top
            self.write(Wm, Pm, idx, val, s, r, top, ok)
        if carry_prefix:
            state['pend_r'].copy_(reads[:, L - CTX_P:])
        return reads, fr, tops


def patch_and_wrap(den):
    """T3's Block patch (its t3_add reads mem.run's per-layer reads), the blocks linked to the HaSH injection, and
    M.shortcut_loss wrapped: before the loss, the chunk's recall is computed (den.hash_ctx)."""
    T3.patch_block()
    for i, blk in enumerate(den.blocks):
        blk.__dict__['t3_mem'] = (den.hash, i)
    if getattr(M, 'hash_wrapped', False):
        return
    inner = M.shortcut_loss

    def wrapped(den_, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, *a, **kw):
        ctx = getattr(den_, 'hash_ctx', None)
        if ctx is not None:
            mem = den_.hash
            s_all = mem.values(x0, fix)
            reads, fr, tops = mem.chunk(s_all, ctx['pos'], episode, valid, ctx['state'], src=ctx.get('foreign'))
            ctx.update(reads=reads, foreign_reads=fr, values=s_all, tops=tops)
            tok = mem.tokens(reads, fix)
            rd = {tok.shape[0]: tok}
            if bool(bootstrap.any()):
                rd.setdefault(int(bootstrap.sum()), tok[bootstrap])
            mem.run = {'mode': 'train', 'reads': [rd] * len(mem.banks)}
        return inner(den_, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, *a, **kw)
    M.shortcut_loss, M.hash_wrapped = wrapped, True


def install(model, threshold=None):
    den = model.denoiser
    den.hash = HaSH(den, PL.load(), threshold).to(DEV)
    assert den.hash.thr is not None, 'run the scaffold check first and set scaffold.threshold'
    patch_and_wrap(den)
    return den.hash


# ---------------------------------------------------------------- training (the T3 run's harness)

def new_lr(u, updates):
    o = CFG['optim']
    peak, wu, fl = o['backbone_lr'] * o['new_lr_multiplier'], o['warmup_updates'], o['new_lr_floor']
    if u <= wu:
        return peak * u / wu
    return peak * (fl + (1 - fl) * 0.5 * (1 + math.cos(math.pi * (u - wu) / max(updates - wu, 1))))


def build(saved, cfg, scratch, steps):
    streams_cls, TP.D.Streams = TP.D.Streams, PR.PosStreams
    try:
        model, opt, stream, ctrl, carry, cache, record, micro = TP.initialize(saved, cfg, scratch, 'native', steps)
    finally:
        TP.D.Streams = streams_cls
    before = {id(p) for p in model.parameters()}
    install(model)
    new = [p for p in model.parameters() if id(p) not in before]
    lrs = sorted({round(g['lr'], 12) for g in opt.param_groups})
    assert lrs == [round(3.000001850550783e-06, 12), round(1.000000616850261e-05, 12)], lrs
    for g in opt.param_groups:
        g['continued'] = True
    opt.add_param_group({'params': new, 'lr': 0.0, 'lr_scale': 1.0, 'weight_decay': CFG['optim']['weight_decay'],
                         'continued': False})
    for p in model.parameters():
        p.requires_grad_(True)
    return model, opt, stream, ctrl, carry, cache, record, micro, new


def train(updates=None, smoke=False, memory_on=True, steps=None, label='train', saves=None):
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    OUT.mkdir(parents=True, exist_ok=True)
    updates = updates or CFG['train']['updates']
    steps = steps or CFG['train']['chunk_steps']
    saves = CFG['train']['saves'] if saves is None else saves
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    assert cfg['data']['context_prefix'] == CTX_P
    with tempfile.TemporaryDirectory(prefix='hash-', dir=str(OUT)) as scratch:
        model, opt, stream, ctrl, carry, cache, record, micro, new = build(saved, cfg, scratch, steps)
        den, mem = model.denoiser, model.denoiser.hash
        d, P = cfg['data'], cfg['data']['context_prefix']
        eps = D.load_split(cfg)['train']
        spos, start = PR.label_positions(eps)
        state = mem.empty(d['streams'])
        rows_all = np.array_split(np.arange(d['streams']), micro)
        base, world_seed = saved['state']['update'], saved['world_seed']
        new_ids = {id(p) for p in new}
        log, t0, times = [], time.time(), []
        print('optimizer', [(g['lr'], g['weight_decay'], len(g['params']), g['continued']) for g in opt.param_groups],
              'new params', sum(p.numel() for p in new), 'chunk', steps, 'micro', micro, 'memory', memory_on,
              'threshold', mem.thr, flush=True)
        for u in range(1, updates + 1):
            torch.cuda.synchronize()
            tu = time.time()
            update = base + u
            chunk = stream.next(steps)
            ctrl.prepare(chunk, stream)
            pos = T3.positions(chunk, spos, start)
            for g in opt.param_groups:
                if not g['continued']:
                    g['lr'] = new_lr(u, updates)
            boot = TR.bootstrap_rows(cfg, world_seed, update)
            fw = np.random.default_rng([cfg['heads']['forecast']['seed'], world_seed, update]).integers(49, size=(d['streams'], steps))
            opt.zero_grad(set_to_none=True)
            logs, rerr = [], []
            for mi, rows in enumerate(rows_all):
                r = torch.as_tensor(rows, device=DEV)
                view = slice(int(rows[0]), int(rows[-1]) + 1)            # contiguous rows: the state updated in place
                mem.run = None
                den.hash_ctx = {'pos': pos[r], 'state': {k_: v[view] for k_, v in state.items()}} if memory_on else None
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], None,
                                                                cfg, boot[rows], update, fw[rows], record[rows], TR.gaze_rows(ctrl, rows, steps))
                if smoke and u == 1:
                    print('memory after forward, micro-batch', mi, f'{torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB', flush=True)
                ((model.harmoniser(TR.groups(terms)) + terms['noise']) / micro).backward()
                if memory_on:                                            # recall error of the new frames' world cells
                    ctx = den.hash_ctx
                    ok = chunk_valid = torch.as_tensor(chunk['valid'][rows][:, P:], device=DEV)
                    e = (ctx['values'][:, P:, :, :16] - ctx['reads'][:, P:, :, :16]).square().sum(-1).mean(-1)
                    rerr.append(e[ok])
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
                logs.append({k_: float(v.detach()) for k_, v in terms.items()})
                mem.run, den.hash_ctx = None, None
            gm = [p.grad for p in model.parameters() if p.grad is not None and id(p) in new_ids]
            gb = [p.grad for p in model.parameters() if p.grad is not None and id(p) not in new_ids]
            norm = lambda gs: float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g_) for g_ in gs]))) if gs else 0.0
            g_new, g_back = norm(gm), norm(gb)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optimizer']['grad_clip'], error_if_nonfinite=True))
            grads = {n_: float(p.grad.norm()) for n_, p in mem.named_parameters() if p.grad is not None} if smoke else None
            opt.step()
            ctrl.learn(int(chunk['valid'][:, P:].sum()))
            torch.cuda.synchronize()
            times.append(time.time() - tu)
            if u == 1 or u % 10 == 0 or u == updates or smoke:
                re_ = torch.cat(rerr) if rerr else torch.zeros(1, device=DEV)
                rec = {'update': u, 'grad_norm': gn, 'grad_norm_new': g_new, 'grad_norm_backbone': g_back,
                       **{k_: float(np.mean([l_[k_] for l_ in logs])) for k_ in logs[0]},
                       'sigma': model.harmoniser.log_sigma.exp().tolist(),
                       'new_lr': next(g['lr'] for g in opt.param_groups if not g['continued']),
                       'gate_norm': [round(float(b.gate.norm()), 6) for b in mem.banks],
                       'coarse_recall_error_per_cell': float(re_.mean()),
                       'sec_per_update': (time.time() - t0) / u, 'sec_last': times[-1],
                       'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
                if grads is not None:
                    rec['grads'] = grads
                log.append(rec)
                print(json.dumps(rec), flush=True)
                (OUT / f'{label}_log.json').write_text(json.dumps(log, indent=1) + '\n')
            if u in saves:
                torch.save({'model': model.state_dict(), 'update': u}, OUT / f'model_{u}.pt')
        return times


def change_times(episodes, rows):
    """Per DEV episode, frame t and map cell: the latest frame <= t - 1 at which the cell's block was seen different from
    its previous sighting (-1: none). Simulator labels, for the readings only."""
    with np.load(W.S.LABELS / 's0_dev_labels.npz') as a:
        spos, sview = a['s_pos'].astype(np.int64), a['s_view'].reshape(len(a['s_view']), -1).astype(np.int64)
    out = []
    for e, s0 in zip(episodes, rows):
        T = e.T + 1
        pos, view = spos[s0:s0 + T], sview[s0:s0 + T]
        blk = np.full((64, 64), -999, np.int64)
        lchg = np.full((64, 64), -1, np.int64)
        lc = np.full((T, MAP), -1, np.int64)
        for t in range(T):
            r, c = pos[t, 0] + KR, pos[t, 1] + KC
            inb = (r >= 0) & (r < 64) & (c >= 0) & (c < 64)
            rr, cc = r[inb], c[inb]
            lc[t][inb] = lchg[rr, cc]
            b = view[t][inb]
            ch = (blk[rr, cc] != -999) & (blk[rr, cc] != b)
            lchg[rr[ch], cc[ch]] = t
            blk[rr, cc] = b
        out.append(lc)
    return out


def record_admissions(adm, tops, ep, ts, valid, labs, cells, first):
    """Every admitted write's world cell (episode, row, col) -> the frames it was written at (labels' geometry, for the
    readings only). tops [B, L, k] world-cell indices; ep / ts [B, L] numpy."""
    tops = tops.cpu().numpy()
    vv = valid.cpu().numpy()
    for b in range(tops.shape[0]):
        for t in range(first, tops.shape[1]):
            if not vv[b, t] or ep[b, t] < 0:
                continue
            e, q = int(ep[b, t]), int(ts[b, t])
            pos = labs[e]['pos'][q]
            for w in tops[b, t]:
                c = int(cells[w])
                adm.setdefault((e, int(pos[0] + KR[c]), int(pos[1] + KC[c])), []).append(q)


def admitted_after_change(adm, lab, lc, e, t):
    """[MAP] bool: the cell's latest observed change (before t) was followed by an admitted write of it before t."""
    out = np.zeros(MAP, bool)
    pos = lab['pos'][t]
    for k in np.flatnonzero(lc[t] >= 0):
        f = int(lc[t, k])
        out[k] = any(f <= a <= t - 1 for a in adm.get((e, int(pos[0] + KR[k]), int(pos[1] + KC[k])), ()))
    return out


# ---------------------------------------------------------------- evaluation (the T3 run's panel, requests and readings)

def load(weights):
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    torch.manual_seed(0)
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(saved['model'])
    install(model)
    if weights != 'start':
        model.load_state_dict(torch.load(weights, map_location=DEV, weights_only=False)['model'])
    model.eval()
    model.gaze_forecast = None
    return model, cfg, saved


MODES = ('memory', 'empty', 'foreign', 'oracle')


def evaluate(weights, label, chunks=None, model_hook=None):
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    OUT.mkdir(parents=True, exist_ok=True)
    model, cfg, saved = load(weights)
    if model_hook is not None:
        model_hook(model)
    den, mem = model.denoiser, model.denoiser.hash
    d, P = cfg['data'], cfg['data']['context_prefix']
    E_ = CFG['eval']
    sc = cfg['edm']['shortcut']
    k = sc['k_max']
    step = k.bit_length() - 1
    split = D.load_split(cfg)
    episodes = [e for e in split['dev'] if e.T >= 256]
    episodes = [episodes[i] for i in np.random.default_rng(E_['seed']).choice(len(episodes), size=E_['episodes'], replace=False)]
    streams = PR.PosStreams(episodes, d['streams'], P, seed=E_['seed'], targets_offsets=D.frame_offsets(episodes))
    spos, start = AU.parts_from_dev(episodes)
    labs = T3.label_tables(episodes, start, 1, E_['reach'])            # HaSH reads frames <= t - 1
    lcs = change_times(episodes, start)
    adm = {}                                                             # (episode, row, col) -> admitted frames
    carry = model.belief.initial(d['streams'], DEV)
    cache = torch.zeros_like(saved['cache'], device=DEV)
    record = model.record.zero(d['streams'], DEV)
    state = mem.empty(d['streams'])
    archive = {}                                                         # (episode, t) -> the frame's patterns [nW, DV] (CPU)
    ramp = {s: sc['ramp'][0] * s / k + sc['ramp'][1] for s in LEVELS}
    micro = cfg['data']['accumulate_at_64']
    rows_out, noise_gen, t0 = [], torch.Generator(device=DEV), time.time()
    nb = len(mem.banks)
    bc = lambda z, y: z.reshape(*z.shape, *[1] * (y.ndim - 2))
    w_of = mem.w_of.cpu().numpy()

    def requests(ctx, x0, prev_action, memory, fix, episode, valid, u, mi):
        epi, ts, src = ctx['ep'], ctx['ts'], ctx['foreign'].cpu().numpy()
        nB, L = valid.shape
        tok = {'memory': mem.tokens(ctx['reads'], fix), 'foreign': mem.tokens(ctx['foreign_reads'], fix)}
        tok['empty'] = torch.zeros_like(tok['memory'])
        choices = [(b, t) for b in range(nB) for t in range(P + 2, L, E_['every']) if bool(valid[b, t]) and epi[b, t] >= 0]
        for a in range(0, len(choices), E_['subset']):
            ch = choices[a:a + E_['subset']]
            b_, t_ = (torch.tensor(z, device=DEV) for z in zip(*ch))
            win = t_[:, None] + torch.arange(-P, 1, device=DEV)
            get = lambda z: z[b_[:, None], win]
            xw = [get(z) for z in x0]
            mem_ = tuple(get(z) for z in memory) if isinstance(memory, tuple) else get(memory)
            aux = (get(prev_action), mem_, get(fix), get(episode), get(valid))
            ee, tt = [int(epi[b, t]) for b, t in ch], [int(ts[b, t]) for b, t in ch]
            lab = [labs[e] for e in ee]
            kd = torch.as_tensor(np.stack([l_['kind'][q] for l_, q in zip(lab, tt)]))
            ex = torch.as_tensor(np.array([l_['exact_at'][q] >= 0 for l_, q in zip(lab, tt)]))
            cw = torch.as_tensor(np.stack([l_['changed'][q] for l_, q in zip(lab, tt)]))
            mv = torch.as_tensor(np.array([l_['moved'][q] for l_, q in zip(lab, tt)]))
            lcm = torch.as_tensor(np.stack([lcs[e][q] >= 0 for e, q in zip(ee, tt)]))
            aac = torch.as_tensor(np.stack([admitted_after_change(adm, labs[e], lcs[e], e, q) for e, q in zip(ee, tt)]))
            masks = {'previous_still': (kd == 0) & ~mv[:, None], 'previous_moved': (kd == 0) & mv[:, None],
                     'recent_return': kd == 1, 'archived': kd == 2, 'archived_exact_pose': (kd == 2) & ex[:, None],
                     'archived_unseen_pose': (kd == 2) & ~ex[:, None], 'archived_changed_written': (kd == 2) & cw,
                     'archived_changed_admitted': (kd == 2) & lcm & aac, 'archived_changed_not_admitted': (kd == 2) & lcm & ~aac,
                     'new': kd == 3}
            # supplied evidence: each archived world cell's recall replaced by its pattern at its latest sighting
            orc = get(ctx['reads']).clone()                              # [n, P + 1, nW, DV]
            served, ocells = np.zeros(len(ch), bool), np.zeros(len(ch), np.int64)
            for n_ in range(len(ch)):
                for k_, e_src, slot in T3.oracle_source(lab[n_], tt[n_], 1 + E_['reach']):
                    wk, ws = int(w_of[k_]), int(w_of[slot])
                    if wk < 0 or ws < 0 or (ee[n_], e_src) not in archive:
                        continue
                    orc[n_, -1, wk] = archive[(ee[n_], e_src)][ws].to(DEV).float()
                    served[n_], ocells[n_] = True, ocells[n_] + 1
            tok_orc = mem.tokens(orc, aux[2])
            fdist = np.array([epi[src[b], t] != epi[b, t] for b, t in ch])
            res = {'n': len(ch), 'ep': np.array(ee), 'ts': np.array(tt), 'oracle_served': served, 'oracle_cells': ocells,
                   'foreign_distinct': fdist, 'counts': {kn: mk.sum(-1).numpy() for kn, mk in masks.items()}}
            for s in LEVELS:
                noise_gen.manual_seed(int(1_000_003 * u + 1009 * mi + 101 * a + s))
                noise = [torch.randn(z.shape, device=DEV, generator=noise_gen) for z in xw]
                sig = torch.full((len(ch), P + 1), sc['context_signal'], device=DEV, dtype=torch.long)
                sig[:, -1] = s
                frac = sig.float() / k
                zn = tuple(((1 - bc(frac, a_)) * v + bc(frac, a_) * a_.float()).to(a_.dtype) for a_, v in zip(xw, noise))
                code = M.shortcut_code(sig, torch.full_like(sig, step), k)
                errs = {}
                for mode in MODES:
                    rd = tok_orc if mode == 'oracle' else get(tok[mode])
                    mem.run = {'mode': 'eval', 'reads': [{len(ch): rd}] * nb}
                    with torch.no_grad(), TR.autocast(DEV, cfg):
                        out = den(zn, (code, code), *aux)
                    mem.run = None
                    e_p = (out[0][:, -1].float() - xw[0][:, -1].float()).square().sum(-1).cpu()
                    e_g = (out[1][:, -1].float() - xw[1][:, -1].float()).square().sum((-1, -2)).cpu()
                    e_v = (out[2][:, -1].float() - xw[2][:, -1].float()).square().sum(-1).cpu()
                    r_ = {kn: (e_p[:, :MAP] * mk).sum(-1).numpy() for kn, mk in masks.items()}
                    r_.update(hud=e_p[:, MAP:].sum(-1).numpy(), glimpse=e_g.numpy(), lighting=e_v.numpy(),
                              full=(e_p.sum(-1) + e_g + e_v).numpy())
                    errs[mode] = r_
                res[s] = {'errs': errs, 'ramp': ramp[s]}
            rows_out.append(res)

    def evaluator(den_, x0, prev_action, memory, fix, episode, valid, *a, **kw):
        ctx = den_.hash_eval
        with torch.no_grad():
            s_all = mem.values(x0, fix)
            reads, fr, tops = mem.chunk(s_all, ctx['pos'], episode, valid, ctx['state'], src=ctx['foreign'])
            ctx.update(reads=reads, foreign_reads=fr)
            record_admissions(adm, tops, ctx['ep'], ctx['ts'], valid, labs, mem.cells.cpu().numpy(), P)
            for b in range(valid.shape[0]):
                for t in range(P, valid.shape[1]):
                    if bool(valid[b, t]) and ctx['ep'][b, t] >= 0:
                        archive[(int(ctx['ep'][b, t]), int(ctx['ts'][b, t]))] = s_all[b, t].half().cpu()
            if ctx['score']:
                requests(ctx, x0, prev_action, memory, fix, episode, valid, ctx['u'], ctx['mi'])
        mem.run = None
        return torch.zeros_like(valid, dtype=torch.float32)

    base_u = saved['state']['update']
    prev_loss = M.shortcut_loss
    for u in range(1, (chunks or E_['chunks']) + 1):
        chunk = streams.next(64)
        pos = T3.positions(chunk, spos, start)
        boot = TR.bootstrap_rows(cfg, saved['world_seed'], base_u + u)
        for mi, rows in enumerate(np.array_split(np.arange(d['streams']), micro)):
            r = torch.as_tensor(rows, device=DEV)
            view = slice(int(rows[0]), int(rows[-1]) + 1)
            den.hash_eval = {'pos': pos[r], 'state': {kk: v[view] for kk, v in state.items()}, 'score': u > E_['warm'],
                             'u': u, 'mi': mi, 'foreign': torch.roll(torch.arange(len(rows), device=DEV), len(rows) // 2),
                             'ep': chunk['ep_index'][rows], 'ts': chunk['ts'][rows]}
            M.shortcut_loss = evaluator
            try:
                with torch.no_grad():
                    _, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base_u + u, None, record[rows], None)
            finally:
                M.shortcut_loss = prev_loss
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
        print('chunk', u, 'requests', sum(x['n'] for x in rows_out), f'{time.time() - t0:.0f} s', flush=True)
    save_eval(rows_out, label)


def save_eval(rows, label):
    kinds = list(rows[0]['counts'])
    out = {'ep': np.concatenate([r['ep'] for r in rows]), 'ts': np.concatenate([r['ts'] for r in rows]),
           'oracle_served': np.concatenate([r['oracle_served'] for r in rows]),
           'oracle_cells': np.concatenate([r['oracle_cells'] for r in rows]),
           'foreign_distinct': np.concatenate([r['foreign_distinct'] for r in rows])}
    for kn in kinds:
        out['count_' + kn] = np.concatenate([r['counts'][kn] for r in rows])
    for mode in MODES:
        for kn in (*kinds, 'hud', 'glimpse', 'lighting', 'full'):
            out[f'{mode}/{kn}'] = np.concatenate([sum(r[s]['ramp'] * r[s]['errs'][mode][kn] for s in LEVELS) for r in rows])
            out[f'{mode}/s0_{kn}'] = np.concatenate([r[0]['errs'][mode][kn] for r in rows])
    np.savez(OUT / f'eval_{label}.npz', **out)
    other = OUT / 'eval_start.npz'
    summary = summarise(out, label, dict(np.load(other)) if other.exists() and label != 'start' else None)
    (OUT / f'eval_{label}.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary)[:4000], flush=True)


def summarise(out, label, other=None):
    ep = out['ep']
    n_eps = len(np.unique(ep))
    draws = np.random.default_rng(21128).integers(1 << 30, size=(CFG['eval']['bootstrap'], n_eps))
    kinds = [k[len('memory/'):] for k in out if k.startswith('memory/') and not k.startswith('memory/s0_')]
    paired = T3.paired
    s = {'label': label, 'requests': int(len(ep)), 'episodes': n_eps,
         'cells': {k[len('count_'):]: int(out[k].sum()) for k in out if k.startswith('count_')},
         'oracle_served_requests': int(out['oracle_served'].sum()), 'oracle_cells_replaced': int(out['oracle_cells'].sum()),
         'foreign_distinct_requests': int(out['foreign_distinct'].sum())}
    for ref in ('empty', 'foreign'):
        mk = out['foreign_distinct'] if ref == 'foreign' else None
        s[f'memory_vs_{ref}'] = {kn: paired(out[f'memory/{kn}'], out[f'{ref}/{kn}'], ep, draws, mk) for kn in kinds}
        s[f'memory_vs_{ref}_s0'] = {kn: paired(out[f'memory/s0_{kn}'], out[f'{ref}/s0_{kn}'], ep, draws, mk) for kn in kinds}
    s['oracle_vs_memory'] = {kn: paired(out[f'oracle/{kn}'], out[f'memory/{kn}'], ep, draws) for kn in kinds}
    if other is not None:
        assert np.array_equal(other['ep'], ep) and np.array_equal(other['ts'], out['ts'])
        s['memory_vs_start'] = {kn: paired(out[f'memory/{kn}'], other[f'memory/{kn}'], ep, draws) for kn in kinds}
        s['memory_vs_start_s0'] = {kn: paired(out[f'memory/s0_{kn}'], other[f'memory/s0_{kn}'], ep, draws) for kn in kinds}
        s['oracle_vs_start'] = {kn: paired(out[f'oracle/{kn}'], other[f'memory/{kn}'], ep, draws) for kn in kinds}
    return s


# ---------------------------------------------------------------- the scaffold check (before the threshold is fixed)

def dev_panel():
    """The evaluation's 48 DEV episodes, their label rows."""
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    split = D.load_split(saved['cfg'])
    episodes = [e for e in split['dev'] if e.T >= 256]
    E_ = CFG['eval']
    episodes = [episodes[i] for i in np.random.default_rng(E_['seed']).choice(len(episodes), size=E_['episodes'], replace=False)]
    _, start = AU.parts_from_dev(episodes)
    return episodes, start


@torch.no_grad()
def scaffold():
    """Codex: "Check aliasing and sparse support again with those keys, since the measured HaSH capacity and speed came
    from the original scaffold." On the evaluation's 48 DEV episodes (simulator labels, no model):
    1. the original scaffold's (20261128_memory_fit, spatial setting, Nh 2,048) mean active units per world cell; theta
       set so the learned-code scaffold has the same mean;
    2. support: active units per address (mean, p99, max); consistency: the same world cell's code across its sightings
       (cosine); aliasing: distinct world cells of one episode (cosine by distance, share above 0.9);
    3. memory alone on true blocks (one-hot, nothing learned; 20261128_memory_fit's judge): recall at archived revisits
       (gap > 8) with every world cell written each frame, and with the recognition-ranked budget of 4, 8, 16, for the
       learned-code scaffold, and the original scaffold writing every cell, as the reference."""
    OUT.mkdir(parents=True, exist_ok=True)
    episodes, rows = dev_panel()
    with np.load(W.S.LABELS / 's0_dev_labels.npz') as a:
        spos, sview = a['s_pos'].astype(np.int64), a['s_view'].reshape(len(a['s_view']), -1).astype(np.int64)
    parts = PL.load()

    class Den:                                                           # the scaffold needs only the denoiser's shape
        W, blocks = 256, [None] * 8
    mem = HaSH(Den, parts, threshold=0.0).to(DEV)
    cells = mem.cells.cpu().numpy()                                     # screen cells (row-major 9 x 9); map cells < 63
    assert cells.max() < MAP
    kr, kc = KR[cells], KC[cells]
    res = {}
    # 1. the original scaffold's sparsity on the same world cells
    orig = HM.Memory(1, 2048, 16, torch.float32, setting='spatial', seed=0)
    counts, pres = [], []
    sample = np.random.default_rng(7)
    for e, s0 in zip(episodes, rows):
        pos = torch.as_tensor(spos[s0:s0 + e.T + 1], device=DEV)
        for i in range(0, len(pos), 512):                                # the original scaffold: every (frame, cell)
            pi = pos[i:i + 512]
            wr, wc = pi[:, :1] + torch.as_tensor(kr, device=DEV), pi[:, 1:] + torch.as_tensor(kc, device=DEV)
            g = HM.grid(wr, wc, torch.zeros(len(pi), 2, dtype=torch.long, device=DEV))
            counts.append((orig.hippo(g) > 0).sum(-1).float().flatten())
        rel = pos - pos[:1]
        fr = torch.as_tensor(sample.choice(len(rel), size=min(16, len(rel)), replace=False), device=DEV)
        pres.append(mem.pre(rel[fr]).flatten(0, 1))                     # 16 frames per episode for the threshold
    m0 = float(torch.cat(counts).mean())
    pre_all = torch.cat(pres)                                            # [addresses, Nh]
    # theta: mean active count m0 -> the (1 - m0 / Nh) quantile of the drive (bisection on the exact mean)
    lo, hi = float(pre_all.min()), float(pre_all.max())
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if float((pre_all > mid).sum(-1).float().mean()) > m0:
            lo = mid
        else:
            hi = mid
    thr = 0.5 * (lo + hi)
    act = (pre_all > thr).sum(-1).float()
    res['original_scaffold_mean_active'] = m0
    res['original_scaffold_active_p99_max'] = [float(torch.quantile(torch.cat(counts), 0.99)), float(torch.cat(counts).max())]
    res['threshold'] = thr
    res['learned_code_active'] = {'mean': float(act.mean()), 'p50': float(act.median()), 'p99': float(torch.quantile(act, 0.99)),
                                  'max': float(act.max()), 'zero_share': float((act == 0).float().mean())}
    mem.thr = thr
    # 2. consistency and aliasing, per episode: codes of each (frame, world cell) keyed by the true world cell
    same, dist_cos = [], {1: [], 2: [], 3: []}
    alias, pairs = 0, 0
    gen = np.random.default_rng(5)
    for e, s0 in zip(episodes[:16], rows[:16]):
        pos = spos[s0:s0 + min(e.T + 1, 300)]                            # the first 300 frames of 16 episodes
        rel = torch.as_tensor(pos - pos[0], device=DEV)
        h = torch.relu(mem.pre(rel) - thr)                               # [T, nW, Nh]
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        wcell = np.stack([pos[:, 0, None] + kr, pos[:, 1, None] + kc], -1).reshape(-1, 2)
        hf = h.flatten(0, 1)
        key = wcell[:, 0] * 1000 + wcell[:, 1]
        uniq, inv = np.unique(key, return_inverse=True)
        mean_code = torch.zeros(len(uniq), mem.Nh, device=DEV).index_add_(0, torch.as_tensor(inv, device=DEV), hf)
        mean_code = mean_code / mean_code.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        same.append((hf * mean_code[torch.as_tensor(inv, device=DEV)]).sum(-1).cpu())
        uw = np.stack([uniq // 1000, uniq % 1000], -1)
        if len(uniq) > 1:
            i_, j_ = gen.integers(len(uniq), size=(2, 20000))
            keep = i_ != j_
            i_, j_ = i_[keep], j_[keep]
            cs = (mean_code[i_] * mean_code[j_]).sum(-1).cpu().numpy()
            dd = np.abs(uw[i_] - uw[j_]).max(1)
            for dk in (1, 2):
                dist_cos[dk].extend(cs[dd == dk].tolist())
            dist_cos[3].extend(cs[dd >= 3].tolist())
            alias += int((cs > 0.9).sum())
            pairs += len(cs)
    sm = torch.cat(same)
    res['same_world_cell_cosine'] = {'mean': float(sm.mean()), 'p05': float(torch.quantile(sm, 0.05)), 'p01': float(torch.quantile(sm, 0.01))}
    res['distinct_world_cell_cosine'] = {f'chebyshev_{k}' if k < 3 else 'chebyshev_3plus':
                                         {'mean': float(np.mean(v)), 'p95': float(np.quantile(v, 0.95)), 'n': len(v)}
                                         for k, v in dist_cos.items() if v}
    res['distinct_pairs_cosine_above_0.9'] = alias / max(pairs, 1)
    # 3. memory alone on true blocks at archived revisits
    labs = T3.label_tables(episodes, rows, 1, CFG['eval']['reach'])

    def recall_run(admit, original=False):
        hits = tot = 0
        for b0 in range(0, len(episodes), 16):
            eps_ = list(range(b0, min(b0 + 16, len(episodes))))
            Tm = max(episodes[e].T + 1 for e in eps_)
            nB = len(eps_)
            pos = torch.zeros(nB, Tm, 2, dtype=torch.long, device=DEV)
            blocks = torch.zeros(nB, Tm, len(cells), dtype=torch.long, device=DEV)
            valid = torch.zeros(nB, Tm, dtype=torch.bool, device=DEV)
            kind = torch.full((nB, Tm, len(cells)), 3, dtype=torch.int8, device=DEV)
            for b, e in enumerate(eps_):
                T = episodes[e].T + 1
                p = spos[rows[e]:rows[e] + T]
                pos[b, :T] = torch.as_tensor(p - p[0], device=DEV)
                blocks[b, :T] = torch.as_tensor(sview[rows[e]:rows[e] + T][:, cells], device=DEV)
                valid[b, :T] = True
                kind[b, :T] = torch.as_tensor(labs[e]['kind'][:, cells], device=DEV)
            blocks = (blocks - 1).clamp(0, 15)                            # ids 1..16 (20261128_memory_fit's one-hot)
            s_all = torch.nn.functional.one_hot(blocks, 16).float()
            uid = torch.zeros(nB, Tm, dtype=torch.long, device=DEV)
            st = mem.empty(nB, 16)
            if original:                                                  # the original scaffold, every cell
                Wm, Pm = st['W'], st['P']
                wr = None
                for t in range(Tm):
                    absp = torch.as_tensor(np.stack([spos[rows[e] + min(t, episodes[e].T)] for e in eps_]), device=DEV)
                    g = HM.grid(absp[:, :1] + torch.as_tensor(kr, device=DEV), absp[:, 1:] + torch.as_tensor(kc, device=DEV),
                                torch.zeros(nB, 2, dtype=torch.long, device=DEV))
                    h = orig.hippo(g)
                    S = max(int((h > 0).sum(-1).max()), 1)
                    val, idx = h.topk(S, -1)
                    r = HaSH.recall(Wm, idx, val)
                    arch = (kind[:, t] == 2) & valid[:, t, None]
                    hits += int(((r.argmax(-1) == blocks[:, t]) & arch).sum()); tot += int(arch.sum())
                    top = torch.arange(len(cells), device=DEV).expand(nB, -1)
                    mem.write(Wm, Pm, idx, val, s_all[:, t], r, top, valid[:, t])
            else:
                reads, _, _ = mem.chunk(s_all, pos, uid, valid, st, admit=admit, first=0, carry_prefix=False)
                arch = (kind == 2) & valid[..., None]
                hits += int(((reads.argmax(-1) == blocks) & arch).sum()); tot += int(arch.sum())
        return hits / max(tot, 1), tot

    res['recall_true_blocks'] = {}
    for admit in (len(cells), 16, 8, 4):
        t0 = time.time()
        acc, tot = recall_run(admit)
        res['recall_true_blocks'][f'learned_code_admit_{admit}'] = {'recall': acc, 'archived_cells': tot, 'sec': time.time() - t0}
        print(admit, acc, tot, flush=True)
    acc, tot = recall_run(len(cells), original=True)
    res['recall_true_blocks']['original_scaffold_every_cell'] = {'recall': acc, 'archived_cells': tot}
    (OUT / 'scaffold.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


@torch.no_grad()
def replay():
    """Codex (review of e8ba251f): choose the per-frame budget on real coarse latents, not one-hot blocks. The memory
    alone (no world, nothing trained) on P1.5's frozen encoder's clean coarse latents, over the evaluation's DEV panel
    and streams (16 streams, 12 chunks, the first 2 unscored), budgets 8 and 16, and every world cell (62) as HaSH writes:
    - recall error at archived revisits (squared error over the 16 channels), against the zero recall and against the
      cell's own latest sighting (an ideal per-cell memory), at exact and unseen poses;
    - after a change: whether the cell's latest observed change was admitted before the revisit, and the error either way.
    Decision fixed before the run: the budget with the lowest archived recall error."""
    OUT.mkdir(parents=True, exist_ok=True)
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(saved['model'])
    model.eval()

    class Den:
        W, blocks = 256, [None] * 8
    mem = HaSH(Den, PL.load()).to(DEV)
    d, P, E_ = cfg['data'], CTX_P, CFG['eval']
    episodes, _ = dev_panel()
    spos, start = AU.parts_from_dev(episodes)
    labs = T3.label_tables(episodes, start, 1, E_['reach'])
    lcs = change_times(episodes, start)
    cells = mem.cells.cpu().numpy()
    res = {}
    for admit in (16, 8, mem.nW):
        t0 = time.time()
        streams = PR.PosStreams(episodes, d['streams'], P, seed=E_['seed'], targets_offsets=D.frame_offsets(episodes))
        state = mem.empty(d['streams'])
        adm, last_val = {}, {}
        acc = {k: 0.0 for k in ('arch_err', 'arch_zero', 'arch_last', 'arch_n', 'exact_err', 'exact_last', 'exact_n',
                                'unseen_err', 'unseen_last', 'unseen_n', 'chg_adm_n', 'chg_adm_err', 'chg_not_n', 'chg_not_err',
                                'chg_adm_last', 'chg_not_last')}
        for u in range(1, E_['chunks'] + 1):
            chunk = streams.next(64)
            tt = TR.tensors(chunk, DEV)
            with TR.autocast(DEV, cfg):
                pc = torch.cat([model.perception(tt['frames'][r0:r0 + 8], tt['fixation'][r0:r0 + 8]).p.float()
                                for r0 in range(0, d['streams'], 8)])
            s_all = pc[:, :, mem.cells]
            pos = T3.positions(chunk, spos, start)
            for rows in np.array_split(np.arange(d['streams']), 2):
                view = slice(int(rows[0]), int(rows[-1]) + 1)
                reads, _, tops = mem.chunk(s_all[view], pos[view], tt['episode'][view], tt['valid'][view],
                                           {k: v[view] for k, v in state.items()}, admit=admit)
                epi, tsi = chunk['ep_index'][rows], chunk['ts'][rows]
                record_admissions(adm, tops, epi, tsi, tt['valid'][view], labs, cells, P)
                err = (reads - s_all[view]).square().sum(-1).cpu().numpy()       # [b, L, nW]
                sv = s_all[view].cpu().numpy()
                for b in range(len(rows)):
                    for t in range(P, reads.shape[1]):
                        if not bool(tt['valid'][view][b, t]) or epi[b, t] < 0:
                            continue
                        e, q = int(epi[b, t]), int(tsi[b, t])
                        lab = labs[e]
                        ps = lab['pos'][q]
                        keys = [(e, int(ps[0] + KR[c]), int(ps[1] + KC[c])) for c in cells]
                        if u > E_['warm']:
                            kind = lab['kind'][q][cells]
                            ex = lab['exact_at'][q] >= 0
                            chg = lcs[e][q][cells] >= 0
                            aac = admitted_after_change(adm, lab, lcs[e], e, q)[cells]
                            for w in np.flatnonzero(kind == 2):
                                lv = last_val.get(keys[w])
                                if lv is None:
                                    continue
                                el = float(((lv - sv[b, t, w]) ** 2).sum())
                                acc['arch_err'] += err[b, t, w]; acc['arch_zero'] += float((sv[b, t, w] ** 2).sum())
                                acc['arch_last'] += el; acc['arch_n'] += 1
                                g = 'exact' if ex else 'unseen'
                                acc[g + '_err'] += err[b, t, w]; acc[g + '_last'] += el; acc[g + '_n'] += 1
                                if chg[w]:
                                    g = 'chg_adm' if aac[w] else 'chg_not'
                                    acc[g + '_n'] += 1; acc[g + '_err'] += err[b, t, w]; acc[g + '_last'] += el
                        for w, kk in enumerate(keys):                    # this frame's sightings, after its reads
                            last_val[kk] = sv[b, t, w]
        acc = {k_: float(v) for k_, v in acc.items()}                      # numpy scalars -> JSON
        n = lambda k: max(acc[k], 1)
        res[f'admit_{admit}'] = {
            'archived_cells': int(acc['arch_n']),
            'archived_recall_error': acc['arch_err'] / n('arch_n'),
            'archived_zero_recall_error': acc['arch_zero'] / n('arch_n'),
            'archived_latest_sighting_error': acc['arch_last'] / n('arch_n'),
            'exact_pose': {'cells': int(acc['exact_n']), 'recall_error': acc['exact_err'] / n('exact_n'),
                           'latest_sighting_error': acc['exact_last'] / n('exact_n')},
            'unseen_pose': {'cells': int(acc['unseen_n']), 'recall_error': acc['unseen_err'] / n('unseen_n'),
                            'latest_sighting_error': acc['unseen_last'] / n('unseen_n')},
            'changed_admitted': {'cells': int(acc['chg_adm_n']), 'recall_error': acc['chg_adm_err'] / n('chg_adm_n'),
                                 'latest_sighting_error': acc['chg_adm_last'] / n('chg_adm_n')},
            'changed_not_admitted': {'cells': int(acc['chg_not_n']), 'recall_error': acc['chg_not_err'] / n('chg_not_n'),
                                     'latest_sighting_error': acc['chg_not_last'] / n('chg_not_n')},
            'sec': time.time() - t0}
        print(admit, json.dumps(res[f'admit_{admit}']), flush=True)
        (OUT / 'replay.json').write_text(json.dumps(res, indent=1) + '\n')
    best = min((k for k in res if k != f'admit_{mem.nW}'), key=lambda k: res[k]['archived_recall_error'])
    res['decision'] = {'rule': 'the budget (8 or 16) with the lowest archived recall error', 'chosen': best}
    (OUT / 'replay.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res['decision']), flush=True)


# ---------------------------------------------------------------- checks

def reference(mem, s_all, pos, uid, valid, st, tops, first):
    """HaSH's pseudoinverse one write at a time, fp64 (the definition the block write must equal), the same admitted
    cells, the same reset rule. Returns the recall [B, L, nW, dv]."""
    B, L = uid.shape
    Wm, Pm, suid = st['W'].double().clone(), st['P'].double().clone(), st['uid'].clone()
    eye = torch.eye(mem.Nh, device=DEV, dtype=torch.float64) / mem.eps2
    out = torch.zeros(B, L, mem.nW, s_all.shape[-1], device=DEV, dtype=torch.float64)
    for t in range(first, L):
        ok = valid[:, t]
        new = ok & (uid[:, t] != suid)
        Wm[new], Pm[new], suid[new] = 0.0, eye, uid[new, t]
        idx, val = mem.code(pos[:, t])
        h = torch.zeros(B, mem.nW, mem.Nh, device=DEV, dtype=torch.float64).scatter(2, idx, val.double())
        out[:, t] = (h @ Wm) * ok[:, None, None]
        for c in range(tops.shape[-1]):
            hc = h.gather(1, tops[:, t, c][:, None, None].expand(-1, 1, mem.Nh))[:, 0] * ok[:, None]   # [B, Nh]
            sc = s_all[:, t].double().gather(1, tops[:, t, c][:, None, None].expand(-1, 1, s_all.shape[-1]))[:, 0]
            Ph = (Pm @ hc[..., None])[..., 0]
            den_ = 1 + (hc * Ph).sum(-1)
            Wm = Wm + Ph[:, :, None] * (sc - (hc[:, None, :] @ Wm)[:, 0])[:, None, :] / den_[:, None, None]
            Pm = Pm - Ph[:, :, None] * Ph[:, None, :] / den_[:, None, None]
    return out


def parity():
    """Before any run:
    (1) P1.5's loss terms are bit-equal with the memory installed at zero gates, backbone gradients within the
        run-to-run floor;
    (2) the block write equals HaSH's pseudoinverse one write at a time in fp64 (same admitted cells), with a carried
        state, an episode starting mid-chunk and padding;
    (3) causality: a frame's pattern reaches recalls from frame t + 1 on, never earlier;
    (4) two chunks with the prefix overlap equal one chain (new frames' recall; the prefix keeps its carried recall);
    (5) with the gates opened, every injection parameter gets a finite, nonzero gradient through the real model in its
        training form, and the bootstrap rows' teacher passes read the memory."""
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    split = D.load_split(cfg)
    spos, start = PR.label_positions(split['train'])
    n_s = 4
    streams = PR.PosStreams(split['train'], n_s, CTX_P, seed=1, targets_offsets=D.frame_offsets(split['train']))
    chunk = streams.next(64)
    boot = np.array([True, False, True, False])

    def run_model(mdl, with_mem):
        mdl.train()
        mdl.gaze_forecast = None
        carry = mdl.belief.initial(n_s, DEV)
        cache = torch.zeros(n_s, CTX_P + 1, saved['cache'].shape[-1], device=DEV)
        record = mdl.record.zero(n_s, DEV)
        den = mdl.denoiser
        if with_mem:
            den.hash_ctx = {'pos': T3.positions(chunk, spos, start), 'state': den.hash.empty(n_s)}
        torch.manual_seed(1)
        torch.cuda.manual_seed(1)
        mdl.zero_grad(set_to_none=True)
        terms = TR.p1_losses(mdl, chunk, carry, cache, None, cfg, boot, 20000, None, record, None)[0]
        (sum(TR.groups(terms).values()) + terms['noise']).backward()
        grads = {n_: p.grad.detach().clone() for n_, p in mdl.named_parameters() if p.grad is not None and '.hash.' not in n_}
        mgrads = {n_: p.grad.detach().clone() for n_, p in mdl.named_parameters() if p.grad is not None and '.hash.' in n_}
        if with_mem:
            den.hash_ctx, den.hash.run = None, None
        return {k_: float(v.detach()) for k_, v in terms.items()}, grads, mgrads

    def fresh(memory):
        mdl = M.M0(cfg).to(DEV)
        mdl.load_state_dict(saved['model'])
        mdl.denoiser.checkpoint = cfg['p1']['activation_checkpointing']
        if memory:
            install(mdl)
        return mdl

    ref = fresh(False)
    t_ref, g_ref, _ = run_model(ref, False)
    del ref
    torch.cuda.empty_cache()
    model = fresh(True)
    mem = model.denoiser.hash
    t_off, g_off, _ = run_model(model, False)
    T3.APPLIED.clear()
    t_mem, g_mem, _ = run_model(model, True)
    maxdiff = lambda ga, gb: max(float((ga[k_] - gb[k_]).abs().max()) for k_ in ga)
    res['1_terms_equal_ref_off_mem'] = [t_ref == t_off, t_off == t_mem]
    res['1_backbone_grad_max_abs_diff_ref_off_mem'] = [maxdiff(g_ref, g_off), maxdiff(g_off, g_mem)]
    res['1_injections'] = {str(k_): v for k_, v in sorted(T3.APPLIED.items())}
    with torch.no_grad():
        for b in mem.banks:
            b.gate.fill_(0.05)
    T3.APPLIED.clear()
    t5, _, mg5 = run_model(model, True)
    names = ['denoiser.hash.' + n_ for n_, _ in mem.named_parameters()]
    good = lambda n_: n_ in mg5 and bool(mg5[n_].isfinite().all()) and float(mg5[n_].abs().sum()) > 0
    res['5_new_params'] = len(names)
    res['5_with_finite_nonzero_grad'] = sum(good(n_) for n_ in names)
    res['5_missing'] = [n_ for n_ in names if not good(n_)]
    res['5_injections'] = {str(k_): v for k_, v in sorted(T3.APPLIED.items())}
    res['5_g1_changed'] = t5['g1'] != t_ref['g1']
    del model
    torch.cuda.empty_cache()
    # (2)-(4) on DEV-like synthetic chunks through the module: random walks, random patterns
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))
    nB = 3

    def walk(L, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        steps_ = torch.randint(-1, 2, (nB, L, 2), device=DEV, generator=g) * (torch.rand(nB, L, 1, device=DEV, generator=g) < 0.5)
        return steps_.cumsum(1), torch.randn(nB, L, mem.nW, DV, device=DEV, generator=g)

    L = 72
    pos, s_all = walk(L, 11)
    uid = torch.full((nB, L), 7, dtype=torch.long, device=DEV)
    uid[1, 40:] = 8
    valid = torch.ones(nB, L, dtype=torch.bool, device=DEV)
    valid[2, :12] = False
    uid[2] = 9
    pre_pos, pre_s = walk(200, 12)                                       # a carried state: 200 earlier frames of episode 7
    st = mem.empty(nB)
    st['uid'][:2] = 7
    mem.chunk(pre_s[:2], pre_pos[:2], torch.full((2, 200), 7, dtype=torch.long, device=DEV),
              torch.ones(2, 200, dtype=torch.bool, device=DEV), {k_: v[:2] for k_, v in st.items()}, first=0, carry_prefix=False)
    st0 = {k_: v.clone() for k_, v in st.items()}
    reads, _, tops = mem.chunk(s_all, pos, uid, valid, st, first=CTX_P)
    ref_reads = reference(mem, s_all, pos, uid, valid, st0, tops, CTX_P)
    res['2_recall_rel_err'] = rel(reads[:, CTX_P:], ref_reads[:, CTX_P:])
    res['2_recall_rel_err_per_stream'] = [rel(reads[i, CTX_P:], ref_reads[i, CTX_P:]) for i in range(nB)]
    res['2_admitted_per_frame'] = int(tops.shape[-1])
    # (3) causality
    s2 = s_all.clone()
    t0 = 30
    s2[:, t0] += 3.0
    st_b = {k_: v.clone() for k_, v in st0.items()}
    reads2, _, _ = mem.chunk(s2, pos, uid, valid, st_b, first=CTX_P)
    dif = (reads2 - reads).abs().flatten(2).amax(-1).amax(0)
    res['3_first_changed_frame'] = int((dif > 1e-6 * float(reads.abs().max())).nonzero().min())
    res['3_expected_first_changed'] = t0 + 1
    # (4) one chain against two chunks with the overlap
    Lg = 2 * L - CTX_P
    pg, sg = walk(Lg, 21)
    ug = torch.full((nB, Lg), 7, dtype=torch.long, device=DEV)
    vg = torch.ones(nB, Lg, dtype=torch.bool, device=DEV)
    stf = {k_: v.clone() for k_, v in st0.items()}
    full, _, _ = mem.chunk(sg, pg, ug, vg, stf, first=CTX_P)
    stc = {k_: v.clone() for k_, v in st0.items()}
    mem.chunk(sg[:, :L], pg[:, :L], ug[:, :L], vg[:, :L], stc, first=CTX_P)
    second, _, _ = mem.chunk(sg[:, L - CTX_P:], pg[:, L - CTX_P:], ug[:, L - CTX_P:], vg[:, L - CTX_P:], stc, first=CTX_P)
    res['4_carry_vs_one_chain_rel_err'] = rel(second, full[:, L - CTX_P:])
    (OUT / 'parity.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'scaffold':
        scaffold()
    elif cmd == 'parity':
        parity()
    elif cmd == 'replay':
        replay()
    elif cmd == 'smoke':
        train(updates=3, smoke=True, label='smoke', saves=[])
    elif cmd == 'cost':
        res = {}
        for name, on, steps, n in (('memory_64', True, 64, 11), ('p15_64', False, 64, 11),
                                   ('memory_256', True, 256, 5), ('p15_256', False, 256, 5)):
            torch.cuda.reset_peak_memory_stats()
            t = train(updates=n, memory_on=on, steps=steps, label='cost_' + name, saves=[])
            res[name] = {'sec_per_update_after_first': float(np.mean(t[1:])), 'all': t,
                         'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
            torch.cuda.empty_cache()
        P1 = {'updates_64': 12500, 'updates_256': 3125}
        sec = lambda name: res[name]['sec_per_update_after_first']
        res['projected_added_hours_per_P1'] = ((sec('memory_64') - sec('p15_64')) * P1['updates_64']
                                               + (sec('memory_256') - sec('p15_256')) * P1['updates_256']) / 3600
        res['projected_p15_hours_per_P1'] = (sec('p15_64') * P1['updates_64'] + sec('p15_256') * P1['updates_256']) / 3600
        (OUT / 'cost.json').write_text(json.dumps(res, indent=1) + '\n')
        print(json.dumps(res), flush=True)
    elif cmd == 'train':
        train(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == 'eval':
        evaluate(sys.argv[2] if sys.argv[2] == 'start' else Path(sys.argv[2]), sys.argv[3])
    elif cmd == 'eval-smoke':                                            # 3 chunks (1 scored); 'opened': gates opened
        opened = len(sys.argv) > 2 and sys.argv[2] == 'opened'

        def hook(model):
            with torch.no_grad():
                for b in model.denoiser.hash.banks:
                    b.gate.fill_(0.05)
        evaluate('start', 'smoke_opened' if opened else 'smoke', chunks=3, model_hook=hook if opened else None)
