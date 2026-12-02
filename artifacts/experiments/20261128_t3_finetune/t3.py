"""World-T3's test-time-training memory (arXiv 2610.17434) fine-tuned into P1.5, the full P1 objective (the user, 11-28:
"setup everything needed for the T3 finetune ... a full fine-tune so we maximize the chance of success"; Codex reviews
before it runs; eight banks after Codex's 20261128_t3_eight_banks). Settings and sources: config.yaml. Plan: PLAN.md.

**The memory, as World-T3 builds it** (Sec. 3.2.2, Eq. 2-6, App. C.3), one bank per denoiser layer:
- a frame leaving the recent window is written as one key-value pair per layer: k = phi_K(pose), v = phi_V(h), h the
  frame's clean hidden state at that layer, detached;
- phi(k) = gelu(W1 k); the readout solves the weighted ridge regression over every pair written so far,
  min_W sum_i w_i |v_i - W phi_i|^2 + lambda |W - W2^(0)|^2 (Eq. 3), P0 = I / lambda;
- the read at the target pose, m = W phi(k_target) (Eq. 5), enters the layer after its attention through a learned
  projection and per-channel gate, h <- h + gamma (.) W_out m (Eq. 6);
- phi_K, W1, phi_V, w, W2^(0), W_out and gamma are learned through the update by the world's loss; the recent window's
  frames stay in the attention (P1.5's temporal layers, unchanged).

**Computed exactly, in one factorisation per chunk** (Codex's prefix solve, 20261128_hash_selective / t3_eight_banks):
the chunk's writes form one observation-space system K = Phi P Phi^T + diag(1 / w); the leading blocks of its Cholesky
factor are the factors of every past-only system, so each frame's read is World-T3's recursion (Eq. 4) at that frame.
Episodes starting inside the chunk get their own blocks (K is block-diagonal by episode) and start from P0, W2^(0).
The carried state is kept in information form (P, B = sum w v phi^T): the carried readout (lambda W2^(0) + B) P is
rebuilt with the current W2^(0) at every chunk. The small solves run in fp64 (Codex: all-fp32 gave 2.9% key-gradient
error at 256 steps; mixed < 2e-5).

**Adapted to our architecture, and why** (config.yaml, PLAN.md):
- the block is one frame (our generation unit); the window is P1.5's (4 frames);
- the pose is decision 6's learned location code at the displacement since the episode's first frame (the raymap of a
  translating top-down camera is a function of that position alone);
- the clean hidden state: each layer's state of the frame in its context role (our sampler's context pass), computed
  by one no-grad pass of the chunk at the context level;
- the value keeps the screen layout (16 channels per cell plus lighting; a glimpse token's value is added at its cell).

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261128_t3_finetune.t3 parity | smoke | cost | train [updates] | eval <ckpt|start> <label>
"""
import collections
from contextlib import nullcontext
import importlib
import inspect
import json
import math
import os
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

C = importlib.import_module('artifacts.experiments.20261127_cache_free.cache_free')
AU = importlib.import_module('artifacts.experiments.20261127_cache_free.audit')
TP = importlib.import_module('artifacts.experiments.20261123_step_costs.training_perf')
PL, W, D, M, TR, PR, DEV, N, G = C.PL, C.W, C.D, C.M, C.TR, C.PR, C.DEV, C.N, C.G
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = yaml.safe_load((HERE / 'config.yaml').read_text())
OUT = HERE / 'run'
NT = N + G + 1                    # percept tokens per frame: 81 periphery, 9 glimpse, 1 lighting (the 4 memory tokens follow)
SLOTS = N + 1                     # value slots: the 81 screen cells (glimpse values added at their cells) and lighting
MAP = 63                          # map cells: the first 7 rows of the 9 x 9 screen grid (the last 2 are the HUD)
KR, KC = np.arange(MAP) // 9 - 3, np.arange(MAP) % 9 - 4   # map cell -> (row, col) offset from the player
CTX_P = 8                         # P1.5's context prefix (data.context_prefix), asserted at load
LEVELS = (0, 2, 4, 6)             # the audits' four signal levels
APPLIED = collections.Counter()   # (mode, layer, batch) -> injections, for the parity checks


# ---------------------------------------------------------------- the memory

class Bank(nn.Module):
    """One layer's World-T3 module."""

    def __init__(self, n_in, width, c, m):
        super().__init__()
        self.phi_k = nn.Sequential(nn.Linear(n_in, m['pose_hidden']), nn.GELU(), nn.Linear(m['pose_hidden'], m['key_dim']))
        self.W1 = nn.Linear(m['key_dim'], m['features'], bias=False)
        self.phi_v = nn.Linear(width, c)
        self.w_head = nn.Linear(c, 1)
        nn.init.zeros_(self.w_head.weight)
        nn.init.constant_(self.w_head.bias, math.log(math.expm1(m['write_weight_init'])))
        self.W2_0 = nn.Parameter(torch.zeros(SLOTS * c, m['features']))
        self.out = nn.Linear(c, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(width))                   # zero: the start is P1.5 exactly


class Memory(nn.Module):
    def __init__(self, den, code_w, sc):
        super().__init__()
        m = CFG['memory']
        self.D, self.c, self.lam, self.window = m['features'], m['value_channels'], m['lambda'], den.window
        assert self.window == m['window'] and m['banks'] == len(den.blocks)
        self.dv, self.width = SLOTS * self.c, den.W
        self.register_buffer('code', code_w.detach().float().clone())     # [phases, 2], decision 6's trained code
        self.banks = nn.ModuleList([Bank(2 * self.code.shape[0], den.W, self.c, m) for _ in den.blocks])
        self.sc = dict(sc)
        self.run = None

    def feature(self, i, pos):
        """pos [..., 2] (cells since the episode's first frame) -> phi [..., D] (fp32)."""
        return self.phase_feature(i, pos.float() @ self.code.T)

    def phase_feature(self, i, th):
        b = self.banks[i]
        return F.gelu(b.W1(b.phi_k(torch.cat([th.cos(), th.sin()], -1))))

    def value(self, i, h, fix):
        """Hidden states h [B, T, NT, W] of frames -> values [B, T, SLOTS * c]: phi_V per token, each glimpse token's
        value added at the screen cell it shows."""
        v = self.banks[i].phi_v(h)
        cells = v[:, :, :N].scatter_add(2, M.window(fix)[..., None].expand(-1, -1, -1, v.shape[-1]), v[:, :, N:N + G])
        return torch.cat([cells, v[:, :, N + G:NT]], 2).float().flatten(2)

    def weight(self, i, val):
        return F.softplus(self.banks[i].w_head(val.unflatten(-1, (SLOTS, self.c)).mean(2)))[..., 0] + 1e-4

    def whiten(self, lower, key_rhs, value_rhs):
        return (torch.linalg.solve_triangular(lower,key_rhs,upper=False),
                torch.linalg.solve_triangular(lower,value_rhs,upper=False))

    def tokens(self, m, fix):
        """Reads in value slots [B, T, SLOTS, c] -> per percept token [B, T, NT, c] (a glimpse token reads its cell)."""
        cells = M.window(fix)[..., None].expand(-1, -1, -1, self.c)
        return torch.cat([m[:, :, :N], m[:, :, :N].gather(2, cells), m[:, :, N:]], 2)

    def empty(self, n):
        nb, Dm, w_ = getattr(self, 'store_count', len(self.banks)), self.D, self.window
        return {'P': (torch.eye(Dm, device=DEV, dtype=torch.float64) / self.lam).expand(n, nb, Dm, Dm).contiguous(),   # fp64
                'Wd': torch.zeros(n, nb, self.dv, Dm, device=DEV),
                'uid': torch.full((n,), -1, dtype=torch.long, device=DEV),
                'pend_h': torch.zeros(n, nb, w_ + CTX_P, NT, self.width, device=DEV),
                'pend_fix': torch.ones(n, w_ + CTX_P, 2, dtype=torch.long, device=DEV),
                'pend_pos': torch.zeros(n, w_ + CTX_P, 2, dtype=torch.long, device=DEV),
                'pend_ok': torch.zeros(n, w_ + CTX_P, dtype=torch.bool, device=DEV),
                'pend_uid': torch.full((n, w_ + CTX_P), -1, dtype=torch.long, device=DEV)}

    def solve(self, i, keys, vals, wts, wrote, euid, uid, valid, st, q, rvalid, js, read_factors=None):
        """Bank i over a chunk. Writes in order a = 0..E-1 (the `window` frames pending from the previous chunk, then the
        chunk's own), write a at step a + 1, made only where `wrote`; frame j reads every write a + 1 <= j of its own
        episode. keys [B, E, D], vals [B, E, dv], wts [B, E], wrote / euid [B, E]; uid / valid [B, L] of the reading
        frames; st the carried {'P' [B, D, D], 'Wd' [B, dv, D], 'uid' [B]} (detached), the readout being
        W2 = lambda W2^(0) P + Wd (World-T3's Eq. 4 recursion splits exactly so: Wd is the recursion run from a zero base,
        bounded like W2, and the current W2^(0) enters every chunk); q [B, L, D] the read keys.
        Returns the reads [B, L, dv] and the state after step js (the next chunk's frame 0), detached."""
        b, lam = self.banks[i], self.lam
        Dm, E, L = keys.shape[2], keys.shape[1], uid.shape[1]
        Pc, Wdc = st['P'], st['Wd']
        Wc = b.W2_0 @ (lam * Pc).float() + Wdc                           # the carried readout with the current base
        W0 = b.W2_0
        cw, cr = euid == st['uid'][:, None], uid == st['uid'][:, None]   # writes / reads in the carried episode
        f = keys * wrote[..., None]
        # P phi in fp64: P's eigenvalues span ~0.05..1/lambda = 1000, and repeated poses cancel (fp32 made K indefinite
        # on a DEV chunk, eigenvalue -0.05 against a floor ~1; Codex found the same in HaSH's starting covariance)
        f64 = f.double().transpose(1, 2)
        PH = torch.where(cw[:, None, :], Pc @ f64, f64 / lam)                                       # [B, D, E] fp64
        same = euid[:, :, None] == euid[:, None, :]
        K = (f.double() @ PH) * same
        K = 0.5 * (K + K.transpose(1, 2)) + torch.diag_embed(torch.where(wrote, 1 / wts, torch.ones_like(wts)).double())
        Lo, info = torch.linalg.cholesky_ex(K)
        if bool(info.any()):
            bad = info.nonzero()[:, 0]
            ev = torch.linalg.eigvalsh(K[bad])
            print('innovation not PD', {'bank': i, 'lanes': bad.tolist(), 'info': info[bad].tolist(),
                                        'eig_min': ev.min(-1).values.tolist(), 'eig_max': ev.max(-1).values.tolist(),
                                        'wrote': wrote[bad].sum(-1).tolist(), 'w_min': wts[bad].min(-1).values.tolist(),
                                        'carried_writes': (cw & wrote)[bad].sum(-1).tolist(), 'P_diag_max': Pc[bad].diagonal(dim1=1, dim2=2).max(-1).values.tolist(),
                                        'P_eig_min': torch.linalg.eigvalsh(Pc[bad].double()).min(-1).values.tolist(),
                                        'uid_carried': st['uid'][bad].tolist(), 'K_nan': bool(K.isnan().any())}, flush=True)
            raise FloatingPointError(f'bank {i}: innovation not positive definite')
        base = torch.where(cw[..., None], f @ Wc.transpose(1, 2), f @ W0.T)                          # W_base(a) phi_a
        U, R = self.whiten(Lo, PH.transpose(1, 2), ((vals - base) * wrote[..., None]).double())
        U = U.transpose(1, 2)                                                                       # [B, D, E]
        step, ext = torch.arange(L, device=DEV), torch.arange(E, device=DEV)
        vis = (ext[None, :] + 1 <= step[:, None])[None] & wrote[:, None, :] & (euid[:, None, :] == uid[:, :, None])
        m = torch.where(cr[..., None], q @ Wc.transpose(1, 2), q @ W0.T) + ((q @ U.float()) * vis) @ R.float()
        m = m * rvalid[..., None]
        if read_factors is not None:
            read_factors.update(base=W0, carried=Wc, use_carry=cr, up=U.float(), residual=R.float(), visible=vis)
        with torch.no_grad():
            s_uid = torch.where(valid[:, js], uid[:, js], st['uid'])
            sel = wrote & (ext[None] + 1 <= js) & (euid == s_uid[:, None])
            Us = U * sel[:, None, :]
            cs = (s_uid == st['uid'])[:, None, None]
            Pn = torch.where(cs, Pc, torch.eye(Dm, device=DEV, dtype=torch.float64) / lam) - Us @ Us.transpose(1, 2)
            Pn = 0.5 * (Pn + Pn.transpose(1, 2))                        # kept in fp64
            W2n = torch.where(cs, Wc, W0.expand_as(Wc)) + (R * sel[..., None]).transpose(1, 2).float() @ U.transpose(1, 2).float()
            Wdn = W2n - W0 @ (lam * Pn).float()                          # Codex's update_values form, then the split
        return m, {'P': Pn, 'Wd': Wdn.detach(), 'uid': s_uid}

    def layer(self, i, h, run):
        """Bank i inside the context-role pass: write the frames leaving the window (their hidden states h [B, L, NT, W]
        at this layer, detached), read every frame at its pose. Returns the reads [B, L, dv].
        Every frame is written with the state it had as a NEW frame (chunk index >= P), where its temporal context is
        complete: the previous chunk's last window + P frames come from the carried pending states, never from their
        re-encoding as this chunk's prefix, which lacks the frames before it (Codex's review of 0c874965: up to 3.4%
        different values in the overlap). The order of writes is unchanged: ext frame a = chunk frame a - window."""
        st, w_, L, js, P_ = run['state'], self.window, run['uid'].shape[1], run['js'], CTX_P
        slot = self.store_slot(i) if hasattr(self, 'store_slot') else i
        eh = torch.cat([st['pend_h'][:, slot].to(h.dtype), h[:, P_:]], 1)
        efix = torch.cat([st['pend_fix'], run['fix'][:, P_:]], 1)
        epos = torch.cat([st['pend_pos'], run['pos'][:, P_:]], 1)
        eok = torch.cat([st['pend_ok'], run['valid'][:, P_:]], 1)
        euid = torch.cat([st['pend_uid'], run['uid'][:, P_:]], 1)
        with torch.autocast('cuda', enabled=False):
            keys = self.feature(i, epos)
            q = self.feature(i, run['pos'] if run.get('read_pos') is None else run['read_pos'])
        vals = self.value(i, eh, efix)                                   # under the run's autocast, as the layer itself
        with torch.autocast('cuda', enabled=False):
            wts = self.weight(i, vals)
            nxt = torch.arange(eh.shape[1], device=DEV) + 1               # the step that writes ext frame a
            j = nxt.clamp(max=L - 1)
            wrote = eok & (nxt < L)[None] & run['valid'][:, j] & (run['uid'][:, j] == euid)
            stb = {'P': st['P'][:, slot], 'Wd': st['Wd'][:, slot], 'uid': st['uid']}
            factors = {} if run.get('capture_read_factors') else None
            m, snap = self.solve(i, keys, vals, wts, wrote, euid, run['uid'], run['valid'], stb, q, run['rvalid'], js, factors)
        run['bank'][i] = {'keys': keys, 'q': q, 'vals': vals, 'wts': wts, 'wrote': wrote, 'euid': euid, 'snap': snap,
                          'pend_h': h[:, js - w_:].detach().float(), 'read_factors': factors}
        if run.get('diag'):                                              # parity: the re-encoded prefix's values
            run['bank'][i]['prefix_reencoded'] = self.value(i, h[:, :P_], run['fix'][:, :P_]).detach()
        return m

    def next_state(self, run):
        js, w_ = run['js'], self.window
        sl = slice(js - w_, None)                                        # frames js - window .. L - 1: new frames here
        bk = run['bank']
        new = {'P': torch.stack([b['snap']['P'] for b in bk], 1), 'Wd': torch.stack([b['snap']['Wd'] for b in bk], 1),
               'uid': bk[0]['snap']['uid'], 'pend_h': torch.stack([b['pend_h'] for b in bk], 1),
               'pend_fix': run['fix'][:, sl], 'pend_pos': run['pos'][:, sl], 'pend_ok': run['valid'][:, sl],
               'pend_uid': run['uid'][:, sl]}
        for b in bk:                                                     # the stacked copy is the only one kept
            del b['snap'], b['pend_h']
        return new


def t3_add(self, x):
    """World-T3 Eq. 6 after this block's attention; in the context-role pass the bank first takes this layer's states."""
    link = self.__dict__.get('t3_mem')
    if link is None:
        return x
    mem, i = link
    run = mem.__dict__.get('run')
    if run is None or x.shape[2] < NT:
        return x
    if run['mode'] == 'clean':
        if tuple(x.shape[:2]) != run['shape']:
            return x
        with torch.enable_grad() if run['grad'] else torch.no_grad():
            m = mem.layer(i, x[:, :, :NT].detach(), run)
            tok = mem.tokens(m.unflatten(-1, (SLOTS, mem.c)), run['fix'])
        reads = {tok.shape[0]: tok}
        if run['boot'] is not None and bool(run['boot'].any()):
            reads.setdefault(int(run['boot'].sum()), tok[run['boot']])
        run['reads'][i] = reads
        r = tok.detach()
    else:
        r = run['reads'][i].get(x.shape[0])
        if r is None or r.shape[1] != x.shape[1]:
            return x
    APPLIED[(run['mode'], i, x.shape[0])] += 1
    if self.__dict__.get('t3_end_clean') and t3_values_done(self):
        return x  # The final bank has captured its input, and this pass discards its predictions.
    b = mem.banks[i]
    res = (b.gate * b.out(r.to(x.dtype))).to(x.dtype)
    if (heads := run.get('target_heads')) is not None:
        head = heads[i]
        tail = (head.gate * head.out(r[:, -1:].to(x.dtype))).to(x.dtype)
        res = torch.cat((res[:, :-1], tail), 1)
    return torch.cat([x[:, :, :NT] + res, x[:, :, NT:]], 2)


def t3_values_done(self):
    run = self.__dict__['t3_mem'][0].run
    return run is not None and run['mode'] == 'clean'


def patch_block():
    """Block.forward with t3_add after the attention residual, in both conditioning branches (unchanged otherwise)."""
    if getattr(M.Block, 't3_patched', False):
        return
    src = textwrap.dedent(inspect.getsource(M.Block.forward))
    for line in ('    x = x + g1 * a\n', '        x = x + grp(a, lambda t, j: t * pick(2, j))\n'):
        assert src.count(line) == 1, line
        pad = line[:len(line) - len(line.lstrip())]
        src = src.replace(line, line + pad + 'x = self.t3_add(x)\n' +
                          pad + "if self.__dict__.get('t3_end_clean') and self.t3_values_done():\n" +
                          pad + '    return x, new\n')
    ns = dict(vars(M))
    exec(compile(src, M.__file__, 'exec'), ns)
    M.Block.forward, M.Block.t3_add, M.Block.t3_patched = ns['forward'], t3_add, True
    M.Block.t3_values_done = t3_values_done


def context_pass(den, x0, prev_action, memory, fix, episode, valid, pos, state, boot, gen, grad=True, diag=False,
                 capture_read_factors=False):
    """The chunk in its context role (the sampler's model.context_pass for every frame: one fresh draw to the context
    signal level, finest step), no gradient into the world; each bank takes its layer's states on the way and computes
    every frame's read (with gradient to the memory's parameters when grad). Returns the run."""
    mem = den.t3
    k, tc = den.k_max, mem.sc['context_signal']
    noise = tuple(torch.randn(z.shape, device=DEV, generator=gen) for z in x0)
    zc = tuple(((1 - tc / k) * n_ + tc / k * z.float()).to(z.dtype) for n_, z in zip(noise, x0))
    code = torch.full(tuple(valid.shape), M.shortcut_code(tc, k.bit_length() - 1, k), device=DEV, dtype=torch.long)
    run = {'mode': 'clean', 'grad': grad, 'shape': tuple(valid.shape), 'state': state, 'pos': pos, 'fix': fix,
           'uid': episode, 'valid': valid, 'rvalid': valid, 'js': valid.shape[1] - CTX_P, 'boot': boot, 'diag': diag,
           'reads': [None] * len(mem.banks), 'bank': [None] * len(mem.banks), 'capture_read_factors': capture_read_factors}
    if hasattr(mem, 'prepare_context'):
        mem.prepare_context(run)
    mem.run = run
    ck, den.checkpoint = den.checkpoint, False
    try:
        with torch.no_grad():
            den(zc, (code, code), prev_action, memory, fix, episode, valid)
    finally:
        den.checkpoint = ck
    assert all(r is not None for r in run['reads'])
    run['mode'] = 'train'
    run['new_state'] = mem.next_state(run)
    return run


def install(model, cfg, memory_factory=None):
    """The memory on the denoiser (den.t3), Block patched, M.shortcut_loss wrapped: before the loss, the chunk's
    context-role pass fills the banks and every frame's reads (den.t3_ctx: positions, carried state, noise generator)."""
    den = model.denoiser
    patch_block()
    den.t3 = (Memory(den, PL.load()['code'].W, cfg['edm']['shortcut'])
              if memory_factory is None else memory_factory(den, cfg)).to(DEV)
    for i, blk in enumerate(den.blocks):
        blk.__dict__['t3_mem'] = (den.t3, i)
    if not getattr(M, 't3_wrapped', False):
        inner = M.shortcut_loss

        def wrapped(den_, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, *a, **kw):
            ctx = getattr(den_, 't3_ctx', None)
            if ctx is not None and hasattr(den_.t3, 'shortcut_pass'):
                return den_.t3.shortcut_pass(inner, den_, ctx, x0, prev_action, memory, fix, episode,
                                             valid, sc, bootstrap, *a, **kw)
            if ctx is not None:
                ctx['run'] = context_pass(den_, x0, prev_action, memory, fix, episode, valid, ctx['pos'], ctx['state'],
                                          bootstrap, ctx['gen'], diag=ctx.get('diag', False))
                if ctx.get('to_host'):                                   # off the GPU before the forward and backward
                    with ctx.get('profile_section', nullcontext)('carry_out'):
                        destination = ctx.get('carry_destination')
                        if destination is None:
                            ctx['run']['new_state'] = {k_: v.cpu() for k_, v in ctx['run']['new_state'].items()}
                        else:
                            for key, value in ctx['run'].pop('new_state').items():
                                destination[key].copy_(value)
                if getattr(den_.t3, 'release_training_context', False):
                    # The loss and its adjoints now own the reads. The
                    # evaluator's geometry and original carry are dead here.
                    ctx.pop('state')
                    ctx['run'].pop('state')
                    for bank in ctx['run']['bank']:
                        for key in ('keys', 'q', 'vals', 'euid', 'read_factors'):
                            bank.pop(key, None)
            return inner(den_, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, *a, **kw)
        M.shortcut_loss, M.t3_wrapped, M.t3_inner = wrapped, True, inner
    return den.t3


def positions(chunk, spos, start):
    """[B, L, 2] cells since the episode's first frame (the integrated sensed motion), 0 outside episodes."""
    ep, ts = chunk['ep_index'], chunk['ts']
    ok = ep >= 0
    e = np.where(ok, ep, 0)
    p = spos[start[e] + ts] - spos[start[e]]
    return torch.as_tensor(np.where(ok[..., None], p, 0), device=DEV)


def put_state(state, rows, new):
    for key, v in new.items():
        state[key][rows] = v


# ---------------------------------------------------------------- training

def build(saved, cfg, scratch, steps, install_fn=install):
    """P1.5's full training state (training_perf.initialize: streams, chooser, carried states, AdamW with its moments),
    the memory installed, its parameters in a new group (World-T3's multiplier and schedule)."""
    streams_cls, TP.D.Streams = TP.D.Streams, PR.PosStreams
    try:
        model, opt, stream, ctrl, carry, cache, record, micro = TP.initialize(saved, cfg, scratch, 'native', steps)
    finally:
        TP.D.Streams = streams_cls
    before = {id(p) for p in model.parameters()}
    install_fn(model, cfg)
    new = [p for p in model.parameters() if id(p) not in before]
    lrs = sorted({round(g['lr'], 12) for g in opt.param_groups})
    assert lrs == [round(3.000001850550783e-06, 12), round(1.000000616850261e-05, 12)], lrs   # P1.5's final rates
    for g in opt.param_groups:
        g['continued'] = True
    opt.add_param_group({'params': new, 'lr': 0.0, 'lr_scale': 1.0, 'weight_decay': CFG['optim']['weight_decay'],
                         'continued': False})
    for p in model.parameters():
        p.requires_grad_(True)
    return model, opt, stream, ctrl, carry, cache, record, micro, new


def memory_lr(u, updates):
    """World-T3's memory-stage schedule (App. C.3): linear warm-up, then cosine to floor x peak."""
    o = CFG['optim']
    peak, wu, fl = o['backbone_lr'] * o['memory_lr_multiplier'], o['warmup_updates'], o['memory_lr_floor']
    if u <= wu:
        return peak * u / wu
    return peak * (fl + (1 - fl) * 0.5 * (1 + math.cos(math.pi * (u - wu) / max(updates - wu, 1))))


def train(updates=None, smoke=False, memory_on=True, steps=None, label='train', saves=None, install_fn=install,
          profile_section=nullcontext, route_provider=None, carry_device=False, profile_update=None):
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    OUT.mkdir(parents=True, exist_ok=True)
    updates = updates or CFG['train']['updates']
    steps = steps or CFG['train']['chunk_steps']
    saves = CFG['train']['saves'] if saves is None else saves
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    assert cfg['data']['context_prefix'] == CTX_P
    with tempfile.TemporaryDirectory(prefix='t3-', dir=str(OUT)) as scratch:
        model, opt, stream, ctrl, carry, cache, record, micro, new = build(saved, cfg, scratch, steps, install_fn)
        den, mem = model.denoiser, model.denoiser.t3
        d, P = cfg['data'], cfg['data']['context_prefix']
        eps = D.load_split(cfg)['train']
        spos, start = PR.label_positions(eps)
        state = mem.empty(d['streams'])
        if not carry_device:
            state = {k_: v.cpu().pin_memory() for k_, v in state.items()}
        rows_all = np.array_split(np.arange(d['streams']), micro)
        if memory_on and route_provider is not None:
            route_provider.prepare(mem, stream, steps, updates, rows_all, spos, start)
        base, world_seed = saved['state']['update'], saved['world_seed']
        gen = torch.Generator(device=DEV)
        mem_ids = {id(p) for p in new}
        log, t0, times = [], time.time(), []
        print('optimizer', [(g['lr'], g['weight_decay'], len(g['params']), g['continued']) for g in opt.param_groups],
              'memory params', sum(p.numel() for p in new), 'chunk', steps, 'micro', micro, 'memory', memory_on, flush=True)
        for u in range(1, updates + 1):
            torch.cuda.synchronize()
            if memory_on and hasattr(route_provider, 'before_update'):
                route_provider.before_update(u)
            tu = time.time()
            update = base + u
            with profile_section('data'):
                chunk = stream.next(steps)
            with profile_section('chooser_prepare'):
                ctrl.prepare(chunk, stream)
            with profile_section('metadata'):
                pos = positions(chunk, spos, start)
                for g in opt.param_groups:
                    if not g['continued']:
                        g['lr'] = memory_lr(u, updates)
                boot = TR.bootstrap_rows(cfg, world_seed, update)
                fw = np.random.default_rng([cfg['heads']['forecast']['seed'], world_seed, update]).integers(49, size=(d['streams'], steps))
                opt.zero_grad(set_to_none=True)
            logs, wstat = [], []
            for mi, rows in enumerate(rows_all):
                r = torch.as_tensor(rows, device=DEV)
                gen.manual_seed(int(1_000_003 * update + 1009 * mi + 17))
                mem.run = None
                view = slice(int(rows[0]), int(rows[-1]) + 1)          # this micro-batch's rows, copied to the GPU
                with profile_section('carry_in'):
                    den.t3_ctx = {'pos': pos[r], 'state': {k_: v[view].clone() if carry_device else v[view].to(DEV, non_blocking=True)
                                                         for k_, v in state.items()}, 'gen': gen,
                                  'to_host': True, 'profile_section': profile_section} if memory_on else None
                if memory_on and route_provider is not None:
                    with profile_section('route'):
                        den.t3_ctx['route'] = route_provider.lookup(chunk, rows)
                if memory_on and getattr(mem, 'direct_carry_copy', False):
                    den.t3_ctx['carry_destination'] = {k_: v[view] for k_, v in state.items()}
                with profile_section('loss_forward'):
                    terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows], None,
                                                                    cfg, boot[rows], update, fw[rows], record[rows], TR.gaze_rows(ctrl, rows, steps))
                if smoke and u == 1:
                    print('memory after forward, micro-batch', mi, f'{torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB,',
                          f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB', flush=True)
                with profile_section('backward'):
                    ((model.harmoniser(TR.groups(terms)) + terms['noise']) / micro).backward()
                if smoke and u == 1:
                    print('memory after backward, micro-batch', mi, f'{torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB,',
                          f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB', flush=True)
                with profile_section('bookkeeping'):
                    if memory_on:
                        run = den.t3_ctx['run']
                        if 'new_state' in run:
                            put_state(state, view, run['new_state'])        # host copies, written after the backward
                        for b in run['bank']:
                            wstat.append(b['wts'].detach()[b['wrote']])
                    M.carry_put(carry, rows, c_new)
                    cache[rows], record[rows] = cache_new, rec_new
                    logs.append({k_: float(v.detach()) for k_, v in terms.items()})
                    mem.run, den.t3_ctx = None, None
            with profile_section('grad_checks'):
                gm = [p.grad for p in model.parameters() if p.grad is not None and id(p) in mem_ids]
                gb = [p.grad for p in model.parameters() if p.grad is not None and id(p) not in mem_ids]
                norm = lambda gs: float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g_) for g_ in gs]))) if gs else 0.0
                g_mem, g_back = norm(gm), norm(gb)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optimizer']['grad_clip'], error_if_nonfinite=True))
                grads = {n_: float(p.grad.norm()) for n_, p in mem.named_parameters() if p.grad is not None} if smoke else None
            with profile_section('optimizer'):
                opt.step()
            with profile_section('chooser_learn'):
                ctrl.learn(int(chunk['valid'][:, P:].sum()))
            torch.cuda.synchronize()
            times.append(time.time() - tu)
            if profile_update is not None:
                profile_update(u)
            if u == 1 or u % 10 == 0 or u == updates or smoke:
                ws = torch.cat(wstat).float() if wstat else torch.zeros(2, device=DEV)
                rec = {'update': u, 'grad_norm': gn, 'grad_norm_memory': g_mem, 'grad_norm_backbone': g_back,
                       **{k_: float(np.mean([l_[k_] for l_ in logs])) for k_ in logs[0]},
                       'sigma': model.harmoniser.log_sigma.exp().tolist(),
                       'memory_lr': next(g['lr'] for g in opt.param_groups if not g['continued']),
                       'gate_norm': [round(float(b.gate.norm()), 6) for b in mem.banks],
                       'write_weight_mean_std_p05_p50_p95': [float(ws.mean()), float(ws.std()),
                                                             *[float(x) for x in torch.quantile(ws, torch.tensor([0.05, 0.5, 0.95], device=DEV))]],
                       'sec_per_update': (time.time() - t0) / u, 'sec_last': times[-1],
                       'peak_gib': torch.cuda.max_memory_allocated() / 2 ** 30}
                if grads is not None:
                    rec['memory_grads'] = grads
                log.append(rec)
                print(json.dumps(rec), flush=True)
                path = OUT / f'{label}_log.json'
                staged = path.with_suffix('.json.tmp')
                staged.write_text(json.dumps(log, indent=1) + '\n')
                staged.replace(path)
            if u in saves:
                path = OUT / f'model_{u}.pt'
                staged = path.with_suffix('.pt.tmp')
                torch.save({'model': model.state_dict(), 'update': u}, staged)
                staged.replace(path)
                print(f'checkpoint saved {path} at update {u}', flush=True)
        return times


# ---------------------------------------------------------------- evaluation (DEV requests, the cache-free audit's panel)

def load(weights, install_fn=install):
    """P1.5 with the memory installed; weights: a fine-tuned state ('start' = P1.5 exactly, gates at zero)."""
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    torch.manual_seed(0)
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(saved['model'])
    install_fn(model, cfg)
    if weights != 'start':
        model.load_state_dict(torch.load(weights, map_location=DEV, weights_only=False)['model'])
    model.eval()
    model.gaze_forecast = None
    return model, cfg, saved


def label_tables(episodes, rows, lag, reach):
    """Per DEV episode, from the simulator labels: positions; per frame and map cell the kind (0 previous, 1 recent
    return within the denoiser's reach, 2 archived return, 3 new or out of map), whether a change of the cell's block
    was observed by frame t - lag (so already written), and whether the camera moved; per frame the latest visit of its
    exact position by frame t - lag (written), -1 if none."""
    with np.load(W.S.LABELS / 's0_dev_labels.npz') as a:
        spos, sview = a['s_pos'].astype(np.int64), a['s_view'].reshape(len(a['s_view']), -1).astype(np.int64)
    out = []
    for e, s0 in zip(episodes, rows):
        T = e.T + 1
        pos, view = spos[s0:s0 + T], sview[s0:s0 + T]
        last = np.full((64, 64), -1, np.int64)
        blk = np.full((64, 64), -999, np.int64)
        chg_at = np.full((64, 64), 10 ** 9, np.int64)
        visits = {}
        kind = np.full((T, MAP), 3, np.int8)
        changed = np.zeros((T, MAP), bool)
        moved = np.zeros(T, bool)
        exact_at = np.full(T, -1, np.int64)
        last_at = np.full((T, MAP), -1, np.int64)
        for t in range(T):
            r, c = pos[t, 0] + KR, pos[t, 1] + KC
            inb = (r >= 0) & (r < 64) & (c >= 0) & (c < 64)
            rr, cc = r[inb], c[inb]
            seen = last[rr, cc] >= 0
            last_at[t][inb] = last[rr, cc]
            gap = t - last[rr, cc]
            k = np.full(MAP, 3, np.int8)
            k[inb] = np.where(seen & (gap == 1), 0, np.where(seen & (gap <= reach), 1, np.where(seen, 2, 3)))
            kind[t] = k
            ch = np.zeros(MAP, bool)
            ch[inb] = chg_at[rr, cc] <= t - lag
            changed[t] = ch
            p = (int(pos[t, 0]), int(pos[t, 1]))
            old = [q for q in visits.get(p, ()) if q <= t - lag]
            exact_at[t] = old[-1] if old else -1
            moved[t] = t > 0 and bool((pos[t] != pos[t - 1]).any())
            b = view[t][inb]
            newchg = seen & (blk[rr, cc] != b) & (chg_at[rr, cc] > t)
            chg_at[rr[newchg], cc[newchg]] = t
            last[rr, cc] = t
            blk[rr, cc] = b
            visits.setdefault(p, []).append(t)
        out.append({'pos': pos, 'kind': kind, 'changed': changed, 'moved': moved, 'exact_at': exact_at, 'last_at': last_at})
    return out


def oracle_source(lab, t, lag):
    """Codex's supplied-evidence read, archived cells only (Codex's review: replacing every slot also disturbed 6,248
    cells the previous frame shows): for each map cell of frame t whose kind is archived, the latest earlier frame that
    showed it (more than the denoiser's reach ago, so written) and the screen slot it occupied there. Returns
    [(target slot, source frame, source slot)]. The labels' geometry, for this diagnostic only."""
    pos, out = lab['pos'], []
    for k in np.flatnonzero(lab['kind'][t] == 2):
        e = int(lab['last_at'][t, k])
        if e < 0 or e > t - lag:
            continue
        dr, dc = pos[t, 0] - pos[e, 0] + KR[k], pos[t, 1] - pos[e, 1] + KC[k]
        assert abs(dr) <= 3 and abs(dc) <= 4
        out.append((int(k), e, int((dr + 3) * 9 + dc + 4)))
    return out


MODES = ('memory', 'empty', 'foreign', 'oracle')


def evaluate(weights, label, read_probe=None, install_fn=install, controls=MODES):
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    OUT.mkdir(parents=True, exist_ok=True)
    model, cfg, saved = load(weights, install_fn)
    den, mem = model.denoiser, model.denoiser.t3
    d, P = cfg['data'], cfg['data']['context_prefix']
    E_ = CFG['eval']
    modes = controls if read_probe is None else controls + read_probe.modes
    needs_oracle = 'oracle' in modes
    needs_foreign = 'foreign' in modes
    capture = getattr(read_probe, 'capture', None)
    sc = cfg['edm']['shortcut']
    k = sc['k_max']
    step = k.bit_length() - 1
    lag = mem.window + 1
    split = D.load_split(cfg)
    episodes = [e for e in split['train' if capture else 'dev'] if e.T >= 256]
    episodes = [episodes[i] for i in np.random.default_rng(E_['seed']).choice(len(episodes), size=E_['episodes'], replace=False)]
    streams = PR.PosStreams(episodes, d['streams'], P, seed=E_['seed'], targets_offsets=D.frame_offsets(episodes))
    spos, start = PR.label_positions(episodes) if capture else AU.parts_from_dev(episodes)
    labs = None if capture else label_tables(episodes, start, lag, E_['reach'])
    carry = model.belief.initial(d['streams'], DEV)
    cache = torch.zeros_like(saved['cache'], device=DEV)
    record = model.record.zero(d['streams'], DEV)
    state = mem.empty(d['streams'])
    archive = {}                                                         # (episode, t) -> [banks, dv] fp16 values (CPU)
    ramp = {s: sc['ramp'][0] * s / k + sc['ramp'][1] for s in LEVELS}
    micro = cfg['data']['accumulate_at_64']
    rows_out, wrows, noise_gen, gen, t0 = [], [], torch.Generator(device=DEV), torch.Generator(device=DEV), time.time()
    nb = len(mem.banks)
    bc = lambda z, y: z.reshape(*z.shape, *[1] * (y.ndim - 2))

    def mode_reads(run, fix):
        """Every frame's tokens per bank for the memory, emptied and foreign modes; the oracle is built per request."""
        if hasattr(mem, 'comparison_reads'):
            return mem.comparison_reads(run, fix)
        src = run['foreign']
        reads = {'memory': [run['reads'][i][fix.shape[0]] for i in range(nb)], 'empty': [], 'foreign': []}
        for i in range(nb):
            bk = run['bank'][i]
            q = bk['q']
            reads['empty'].append(mem.tokens((q @ mem.banks[i].W2_0.T * run['valid'][..., None]).unflatten(-1, (SLOTS, mem.c)), fix))
            if not needs_foreign:
                continue
            stb = {'P': run['state']['P'][src, i], 'Wd': run['state']['Wd'][src, i], 'uid': run['state']['uid'][src]}
            mf, _ = mem.solve(i, bk['keys'][src], bk['vals'][src], bk['wts'][src], bk['wrote'][src], bk['euid'][src],
                              run['uid'][src], run['valid'][src], stb, q, run['valid'], run['js'])
            reads['foreign'].append(mem.tokens(mf.unflatten(-1, (SLOTS, mem.c)), fix))
        return reads

    def requests(run, reads, x0, prev_action, memory, fix, episode, valid, u, mi):
        epi, ts, src = run['ep'], run['ts'], run['foreign'].cpu().numpy()
        nB, L = valid.shape
        choices = [(b, t) for b in range(nB) for t in range(P + 2, L, E_['every']) if bool(valid[b, t]) and epi[b, t] >= 0]
        if read_probe is not None:
            run['empty_reads'] = reads.get('empty')
        extra = {} if read_probe is None else read_probe(mem, run, archive, labs, choices)
        for a in range(0, len(choices), E_['subset']):
            ch = choices[a:a + E_['subset']]
            b_, t_ = (torch.tensor(z, device=DEV) for z in zip(*ch))
            win = t_[:, None] + torch.arange(-P, 1, device=DEV)
            get = lambda z: z[b_[:, None], win]
            xw = [get(z) for z in x0]
            mem_ = tuple(get(z) for z in memory) if isinstance(memory, tuple) else get(memory)
            aux = (get(prev_action), mem_, get(fix), get(episode), get(valid))
            if capture is not None:
                native = [get(r) for r in reads['memory']]
                aligned = [torch.cat((r[:, :-1], p[b_, t_][:, None]), 1) for r, p in zip(native, extra['world_write'])]
                capture(den, cfg, xw, aux, aligned)
                continue
            ee, tt = [int(epi[b, t]) for b, t in ch], [int(ts[b, t]) for b, t in ch]
            lab = [labs[e] for e in ee]
            kd = torch.as_tensor(np.stack([l_['kind'][q] for l_, q in zip(lab, tt)]))
            ex = torch.as_tensor(np.array([l_['exact_at'][q] >= 0 for l_, q in zip(lab, tt)]))
            cw = torch.as_tensor(np.stack([l_['changed'][q] for l_, q in zip(lab, tt)]))
            mv = torch.as_tensor(np.array([l_['moved'][q] for l_, q in zip(lab, tt)]))
            masks = {'previous_still': (kd == 0) & ~mv[:, None], 'previous_moved': (kd == 0) & mv[:, None],
                     'recent_return': kd == 1, 'archived': kd == 2, 'archived_exact_pose': (kd == 2) & ex[:, None],
                     'archived_unseen_pose': (kd == 2) & ~ex[:, None], 'archived_changed_written': (kd == 2) & cw,
                     'new': kd == 3}
            # the oracle: the target frame's read in every bank replaced by a stored frame's value (same basis)
            served = np.zeros(len(ch), bool)
            ocells = np.zeros(len(ch), dtype=np.int32)
            if needs_oracle:
                orc = [get(r).clone() for r in reads['memory']]
                for n_, (b, t) in enumerate(ch):
                    visits = oracle_source(lab[n_], tt[n_], lag)
                    ocells[n_] = len(visits)
                    src_cells = [x for x in visits if (ee[n_], x[1]) in archive]
                    if not src_cells:
                        continue
                    served[n_] = True
                    cur = [run['reads_slots'][i][b, t].clone() for i in range(nb)]              # [SLOTS, c] per bank
                    for k_, e_src, slot in src_cells:
                        val = archive[(ee[n_], e_src)].to(DEV).float().unflatten(-1, (SLOTS, mem.c))
                        for i in range(nb):
                            cur[i][k_] = val[i][slot]
                    for i in range(nb):
                        orc[i][n_, -1] = mem.tokens(cur[i][None, None], fix[b, t][None, None])[0, 0]
            fdist = (np.array([epi[src[b], t] != epi[b, t] for b, t in ch]) if needs_foreign else np.zeros(len(ch), bool))
            res = {'n': len(ch), 'ep': np.array(ee), 'ts': np.array(tt), 'oracle_served': served, 'foreign_distinct': fdist,
                   'oracle_cells': ocells,
                   'counts': {kn: mk.sum(-1).numpy() for kn, mk in masks.items()}}
            for s in LEVELS:
                noise_gen.manual_seed(int(1_000_003 * u + 1009 * mi + 101 * a + s))
                noise = [torch.randn(z.shape, device=DEV, generator=noise_gen) for z in xw]
                sig = torch.full((len(ch), P + 1), sc['context_signal'], device=DEV, dtype=torch.long)
                sig[:, -1] = s
                frac = sig.float() / k
                zn = tuple(((1 - bc(frac, a_)) * v + bc(frac, a_) * a_.float()).to(a_.dtype) for a_, v in zip(xw, noise))
                code = M.shortcut_code(sig, torch.full_like(sig, step), k)
                errs = {}
                for mode in modes:
                    if callable(extra.get(mode)):
                        rd = extra[mode](b_, t_, get)
                    elif mode in extra:
                        if mode in getattr(read_probe, 'whole_window', ()):
                            rd = [get(r) for r in extra[mode]]
                        else:
                            # Each target-only arm keeps the earlier native reads.
                            rd = [torch.cat((get(r)[:, :-1], p[b_, t_][:, None]), 1)
                                  for r, p in zip(reads['memory'], extra[mode])]
                    else:
                        rd = orc if mode == 'oracle' else [get(r) for r in reads[mode]]
                    mem.run = {'mode': 'eval', 'reads': [{len(ch): r} for r in rd]}
                    if (head_source := getattr(read_probe, 'target_heads', None)) is not None:
                        mem.run['target_heads'] = head_source(mode, mem)
                    with torch.no_grad(), TR.autocast(DEV, cfg):
                        out = den(zn, (code, code), *aux)
                    mem.run = None
                    e_p = (out[0][:, -1].float() - xw[0][:, -1].float()).square().sum(-1).cpu()   # [n, 81]
                    e_g = (out[1][:, -1].float() - xw[1][:, -1].float()).square().sum((-1, -2)).cpu()
                    e_v = (out[2][:, -1].float() - xw[2][:, -1].float()).square().sum(-1).cpu()
                    r_ = {kn: (e_p[:, :MAP] * mk).sum(-1).numpy() for kn, mk in masks.items()}
                    r_.update(hud=e_p[:, MAP:].sum(-1).numpy(), glimpse=e_g.numpy(), lighting=e_v.numpy(),
                              full=(e_p.sum(-1) + e_g + e_v).numpy())
                    errs[mode] = r_
                res[s] = {'errs': errs, 'ramp': ramp[s]}
            rows_out.append(res)

    def evaluator(den_, x0, prev_action, memory, fix, episode, valid, *a, **kw):
        ctx = den_.t3_eval
        with torch.no_grad():
            run = context_pass(den_, x0, prev_action, memory, fix, episode, valid, ctx['pos'], ctx['state'], None, gen, grad=False,
                               capture_read_factors=ctx['score'] and getattr(read_probe, 'capture_read_factors', False))
            run.update(foreign=ctx['foreign'], ep=ctx['ep'], ts=ctx['ts'], microbatch=ctx['mi'])
            if hasattr(read_probe, 'observe'):
                read_probe.observe(mem, run)
            run['reads_slots'] = []
            for i in range(nb):                                         # the reads again in slot form, for the oracle
                tok = run['reads'][i][valid.shape[0]]
                run['reads_slots'].append(torch.cat([tok[:, :, :N], tok[:, :, NT - 1:NT]], 2))
            w_ = mem.window
            if capture is None:
                use = valid[:, P:].cpu().numpy() & (ctx['ep'][:, P:] >= 0)
                weights = torch.stack([bank['wts'][:, w_ + P:] for bank in run['bank']], -1).float().cpu().numpy()
                for b, offset in zip(*np.nonzero(use)):
                    t = P + offset
                    key = (int(ctx['ep'][b, t]), int(ctx['ts'][b, t]))
                    if needs_oracle:
                        archive[key] = torch.stack([run['bank'][i]['vals'][b, w_ + t] for i in range(nb)]).half().cpu()
                    wrows.append((*key, weights[b, offset]))
            ctx['new_state'] = run['new_state']
            if ctx['score'] or (capture is None and hasattr(mem, 'comparison_reads')):
                reads = mode_reads(run, fix) if capture is None else {
                    'memory': [r[fix.shape[0]] for r in run['reads']]}
                if ctx['score']:
                    requests(run, reads, x0, prev_action, memory, fix, episode, valid, ctx['u'], ctx['mi'])
        mem.run = None
        return torch.zeros_like(valid, dtype=torch.float32)

    base_u = saved['state']['update']
    prev_loss = M.shortcut_loss
    for u in range(1, E_['chunks'] + 1):
        chunk = streams.next(64)
        pos = positions(chunk, spos, start)
        boot = TR.bootstrap_rows(cfg, saved['world_seed'], base_u + u)
        for mi, rows in enumerate(np.array_split(np.arange(d['streams']), micro)):
            r = torch.as_tensor(rows, device=DEV)
            gen.manual_seed(int(1_000_003 * u + 1009 * mi + 17))
            view = slice(int(rows[0]), int(rows[-1]) + 1)
            den.t3_eval = {'pos': pos[r], 'state': {kk: v[view] for kk, v in state.items()}, 'score': u > E_['warm'], 'u': u, 'mi': mi,
                           'foreign': torch.roll(torch.arange(len(rows), device=DEV), len(rows) // 2),
                           'ep': chunk['ep_index'][rows], 'ts': chunk['ts'][rows]}
            M.shortcut_loss = evaluator
            try:
                with torch.no_grad():
                    _, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                                None, cfg, boot[rows], base_u + u, None, record[rows], None)
            finally:
                M.shortcut_loss = prev_loss
            put_state(state, view, den.t3_eval['new_state'])
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
        print('chunk', u, 'requests', sum(x['n'] for x in rows_out), f'{time.time() - t0:.0f} s', flush=True)
    if capture is None:
        save_eval(rows_out, wrows, labs, label, modes)


def save_eval(rows, wrows, labs, label, modes=MODES):
    kinds = list(rows[0]['counts'])
    out = {'ep': np.concatenate([r['ep'] for r in rows]), 'ts': np.concatenate([r['ts'] for r in rows]),
           'oracle_served': np.concatenate([r['oracle_served'] for r in rows]),
           'oracle_cells': np.concatenate([r['oracle_cells'] for r in rows]),
           'foreign_distinct': np.concatenate([r['foreign_distinct'] for r in rows])}
    for kn in kinds:
        out['count_' + kn] = np.concatenate([r['counts'][kn] for r in rows])
    for mode in modes:
        for kn in (*kinds, 'hud', 'glimpse', 'lighting', 'full'):
            out[f'{mode}/{kn}'] = np.concatenate([sum(r[s]['ramp'] * r[s]['errs'][mode][kn] for s in LEVELS) for r in rows])
            out[f'{mode}/s0_{kn}'] = np.concatenate([r[0]['errs'][mode][kn] for r in rows])
    we, wt = np.array([x[0] for x in wrows]), np.array([x[1] for x in wrows])
    out['w'], out['w_ep'], out['w_ts'] = np.array([x[2] for x in wrows]), we, wt      # [frames, banks]
    # novelty of each written frame: map cells new to the episode, and whether its position was visited before
    out['w_new_cells'] = np.array([int((labs[e]['kind'][t] == 3).sum()) for e, t in zip(we, wt)])
    out['w_pose_revisit'] = np.array([bool((labs[e]['pos'][:t] == labs[e]['pos'][t]).all(1).any()) for e, t in zip(we, wt)])
    np.savez(OUT / f'eval_{label}.npz', **out)
    other = OUT / 'eval_start.npz'
    summary = summarise(out, label, dict(np.load(other)) if other.exists() and label != 'start' else None)
    (OUT / f'eval_{label}.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary)[:4000], flush=True)


def paired(a, b, ep, draws, mask=None):
    """100 (a - b) / b summed over requests, with a bootstrap over episodes."""
    if mask is not None:
        a, b, ep = a[mask], b[mask], ep[mask]
    eps, ix = np.unique(ep, return_inverse=True)
    sa, sb = np.bincount(ix, a, len(eps)), np.bincount(ix, b, len(eps))
    pct = 100 * (sa.sum() - sb.sum()) / max(sb.sum(), 1e-12)
    d_ = draws[:, :len(eps)] % len(eps)
    smp = 100 * (sa[d_].sum(1) - sb[d_].sum(1)) / np.maximum(sb[d_].sum(1), 1e-12)
    return [round(float(pct), 3), *[round(float(x), 3) for x in np.quantile(smp, (0.025, 0.975))]]


def summarise(out, label, other=None):
    """Memory against its emptied and foreign forms and the supplied-evidence oracle, on the same weights and requests;
    with other (the start's eval), the same requests' memory against P1.5. Write weights by novelty."""
    ep = out['ep']
    n_eps = len(np.unique(ep))
    draws = np.random.default_rng(21128).integers(1 << 30, size=(CFG['eval']['bootstrap'], n_eps))
    kinds = [k[len('memory/'):] for k in out if k.startswith('memory/') and not k.startswith('memory/s0_')]
    s = {'label': label, 'requests': int(len(ep)), 'episodes': n_eps,
         'cells': {k[len('count_'):]: int(out[k].sum()) for k in out if k.startswith('count_')},
         'oracle_served_requests': int(out['oracle_served'].sum()), 'oracle_cells_replaced': int(out['oracle_cells'].sum()),
         'foreign_distinct_requests': int(out['foreign_distinct'].sum())}
    for ref in ('empty', 'foreign'):
        if f'{ref}/full' not in out:
            continue
        mk = out['foreign_distinct'] if ref == 'foreign' else None
        s[f'memory_vs_{ref}'] = {kn: paired(out[f'memory/{kn}'], out[f'{ref}/{kn}'], ep, draws, mk) for kn in kinds}
        s[f'memory_vs_{ref}_s0'] = {kn: paired(out[f'memory/s0_{kn}'], out[f'{ref}/s0_{kn}'], ep, draws, mk) for kn in kinds}
    if 'oracle/full' in out:
        s['oracle_vs_memory'] = {kn: paired(out[f'oracle/{kn}'], out[f'memory/{kn}'], ep, draws) for kn in kinds}
    if other is not None:
        assert np.array_equal(other['ep'], ep) and np.array_equal(other['ts'], out['ts'])
        s['memory_vs_start'] = {kn: paired(out[f'memory/{kn}'], other[f'memory/{kn}'], ep, draws) for kn in kinds}
        s['memory_vs_start_s0'] = {kn: paired(out[f'memory/s0_{kn}'], other[f'memory/s0_{kn}'], ep, draws) for kn in kinds}
        if 'oracle/full' in out:
            s['oracle_vs_start'] = {kn: paired(out[f'oracle/{kn}'], other[f'memory/{kn}'], ep, draws) for kn in kinds}
    w = out['w']
    bins = {'no_new_cells': out['w_new_cells'] == 0, '1_3_new_cells': (out['w_new_cells'] >= 1) & (out['w_new_cells'] <= 3),
            '4plus_new_cells': out['w_new_cells'] >= 4, 'pose_revisit': out['w_pose_revisit'], 'pose_first_visit': ~out['w_pose_revisit']}
    s['write_weight_by_bank'] = {'mean': w.mean(0).round(4).tolist(), 'p05': np.quantile(w, 0.05, 0).round(4).tolist(),
                                 'p95': np.quantile(w, 0.95, 0).round(4).tolist(),
                                 **{f'mean_{k}': (w[m].mean(0).round(4).tolist() if m.any() else None) for k, m in bins.items()},
                                 'frames': {k: int(m.sum()) for k, m in bins.items()}}
    return s


# ---------------------------------------------------------------- checks

def reference(mem, i, keys, vals, wts, eok, euid, uid, valid, st, q, js, device=None):
    """World-T3's Eq. 4 step by step in fp64 on W2 itself (g = P phi / (1/w + phi^T P phi); W2 += (v - W2 phi) g^T;
    P -= g phi^T P), W2 = W2^(0) and P = I / lambda at an episode's start, with the reset and write rules: the
    definition the batched solve must equal. Returns the reads and the state after step js as (P, Wd = W2 - lambda W2^(0) P)."""
    b, lam = mem.banks[i], mem.lam
    dv_ = device or DEV                                                  # differentiable moves: gradients return to DEV
    Dm, L = keys.shape[2], uid.shape[1]
    kd, vd, wd, qd = (z.double().to(dv_) for z in (keys, vals, wts, q))
    eok, euid, uid, valid = (z.to(dv_) for z in (eok, euid, uid, valid))
    W0 = b.W2_0.double().to(dv_)
    P, s = st['P'].double().to(dv_), st['uid'].to(dv_).clone()
    W2 = lam * W0 @ P + st['Wd'].double().to(dv_)
    eye = torch.eye(Dm, dtype=torch.float64, device=dv_) / lam
    out, snap = [], None
    for j in range(L):
        new = valid[:, j] & (uid[:, j] != s)
        P = torch.where(new[:, None, None], eye, P)
        W2 = torch.where(new[:, None, None], W0.expand_as(W2), W2)
        s = torch.where(new, uid[:, j], s)
        if j >= 1:
            a = j - 1
            ok = (eok[:, a] & valid[:, j] & (euid[:, a] == uid[:, j]))[:, None, None]
            f = kd[:, a]
            Pp = (P @ f[..., None])[..., 0]
            g = Pp / (1 / wd[:, a] + (f * Pp).sum(-1))[:, None]
            W2 = torch.where(ok, W2 + (vd[:, a] - (W2 @ f[..., None])[..., 0])[:, :, None] * g[:, None, :], W2)
            P = torch.where(ok, P - g[:, :, None] * Pp[:, None, :], P)
        if j == js:
            snap = {'P': P.clone(), 'Wd': W2 - lam * W0 @ P, 'uid': s.clone()}
        out.append((W2 @ qd[:, j, :, None])[..., 0] * valid[:, j, None])
    return torch.stack(out, 1), snap


def parity():
    """Before any run:
    (1) P1.5's loss terms and backbone gradients are bit-equal with the memory installed at its zero gates (against the
        same model with the memory off, which measures the run-to-run floor first);
    (2) the batched solve equals World-T3's recursion step by step (reads, carried state, gradients of keys, values,
        weights and base readout), with a carried state, an episode starting inside the chunk, padding, pending writes;
    (3) causality: a frame's value reaches reads from frame e + window + 1 on, never earlier;
    (4) carrying the state across two chunks with the prefix overlap equals one chain over both (all eight banks);
    (5) with the gates opened, every memory parameter receives a finite, nonzero gradient through the real model in its
        training form (activation checkpointing, bootstrap rows), and the bootstrap rows' teacher passes read the memory;
    (6) the wrapped model over two consecutive chunks: the overlap frames chunk 2 writes carry their values from chunk 1,
        where they were new frames (Codex's review: the re-encoded prefix differs)."""
    torch.manual_seed(0)
    res = {}
    rel = lambda a, b: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))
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
            den.t3_ctx = {'pos': positions(chunk, spos, start), 'state': den.t3.empty(n_s),
                          'gen': torch.Generator(device=DEV).manual_seed(5)}
        torch.manual_seed(1)
        torch.cuda.manual_seed(1)
        mdl.zero_grad(set_to_none=True)
        terms = TR.p1_losses(mdl, chunk, carry, cache, None, cfg, boot, 20000, None, record, None)[0]
        (sum(TR.groups(terms).values()) + terms['noise']).backward()   # no gaze head here (its inputs are the chooser's)
        grads = {n_: p.grad.detach().clone() for n_, p in mdl.named_parameters() if p.grad is not None and '.t3.' not in n_}
        mgrads = {n_: p.grad.detach().clone() for n_, p in mdl.named_parameters() if p.grad is not None and '.t3.' in n_}
        if with_mem:
            den.t3_ctx, den.t3.run = None, None
        return {k_: float(v) for k_, v in terms.items()}, grads, mgrads

    def fresh(memory):
        mdl = M.M0(cfg).to(DEV)
        mdl.load_state_dict(saved['model'])
        mdl.denoiser.checkpoint = cfg['p1']['activation_checkpointing']
        if memory:
            install(mdl, cfg)
        return mdl

    ref = fresh(False)
    t_ref, g_ref, _ = run_model(ref, False)                              # before the class is patched
    del ref
    torch.cuda.empty_cache()
    model = fresh(True)
    mem = model.denoiser.t3
    t_off, g_off, _ = run_model(model, False)                            # patched class, memory off: the floor
    APPLIED.clear()
    t_mem, g_mem, _ = run_model(model, True)
    maxdiff = lambda ga, gb: max(float((ga[k_] - gb[k_]).abs().max()) for k_ in ga)
    res['1_terms_equal_ref_off_mem'] = [t_ref == t_off, t_off == t_mem]
    res['1_backbone_grads_bit_equal_ref_off_mem'] = [all(torch.equal(g_ref[k_], g_off[k_]) for k_ in g_ref),
                                                       all(torch.equal(g_off[k_], g_mem[k_]) for k_ in g_off)]
    res['1_backbone_grad_max_abs_diff_ref_off_mem'] = [maxdiff(g_ref, g_off), maxdiff(g_off, g_mem)]
    res['1_terms'] = {'reference': t_ref, 'memory': t_mem}
    res['1_injections'] = {str(k_): v for k_, v in sorted(APPLIED.items())}
    with torch.no_grad():                                                # (5) gates opened
        for b in mem.banks:
            b.gate.fill_(0.05)
            b.W2_0.normal_(0, 0.02)
    APPLIED.clear()
    t5, _, mg5 = run_model(model, True)
    names = ['denoiser.t3.' + n_ for n_, _ in mem.named_parameters()]
    good = lambda n_: n_ in mg5 and bool(mg5[n_].isfinite().all()) and float(mg5[n_].abs().sum()) > 0
    res['5_memory_params'] = len(names)
    res['5_with_finite_nonzero_grad'] = sum(good(n_) for n_ in names)
    res['5_missing'] = [n_ for n_ in names if not good(n_)]
    res['5_injections'] = {str(k_): v for k_, v in sorted(APPLIED.items())}
    res['5_g1_changed'] = t5['g1'] != t_ref['g1']
    # (6) the wrapped model over two consecutive chunks of one stream set (gates zero, carried Mamba / cache / record
    # as in training): the overlap frames chunk 2 writes must carry chunk 1's values, where they were new frames
    with torch.no_grad():
        for b in mem.banks:
            b.gate.zero_()
        st6 = PR.PosStreams(split['train'], n_s, CTX_P, seed=2, targets_offsets=D.frame_offsets(split['train']))
        ch1, ch2 = st6.next(64), st6.next(64)
        den = model.denoiser
        carry = model.belief.initial(n_s, DEV)
        cache = torch.zeros(n_s, CTX_P + 1, saved['cache'].shape[-1], device=DEV)
        record = model.record.zero(n_s, DEV)
        state, runs = den.t3.empty(n_s), []
        for chk in (ch1, ch2):
            den.t3_ctx = {'pos': positions(chk, spos, start), 'state': state, 'gen': torch.Generator(device=DEV).manual_seed(6),
                          'diag': True}
            _, carry, cache, record = TR.p1_losses(model, chk, carry, cache, None, cfg, np.zeros(n_s, bool), 20000, None, record, None)
            runs.append(den.t3_ctx['run'])
            state = runs[-1]['new_state']
        den.t3_ctx, den.t3.run = None, None
        js_, wp = 64, mem.window + CTX_P
        carried = max(rel(runs[1]['bank'][i]['vals'][:, :wp], runs[0]['bank'][i]['vals'][:, js_:]) for i in range(len(mem.banks)))
        reenc = max(rel(runs[1]['bank'][i]['prefix_reencoded'].flatten(2), runs[0]['bank'][i]['vals'][:, js_ + mem.window:])
                    for i in range(len(mem.banks)))
        per_frame = max(float(((runs[1]['bank'][i]['prefix_reencoded'].flatten(2) - runs[0]['bank'][i]['vals'][:, js_ + mem.window:]).norm(dim=-1)
                               / runs[0]['bank'][i]['vals'][:, js_ + mem.window:].norm(dim=-1).clamp_min(1e-12)).max())
                        for i in range(len(mem.banks)))
        res['6_overlap_written_vs_new_frame_rel'] = carried
        res['6_overlap_reencoded_vs_new_frame_rel'] = reenc
        res['6_overlap_reencoded_vs_new_frame_max_per_frame'] = per_frame
        res['6_overlap_frames_written_from_carried'] = int(sum(int(runs[1]['bank'][i]['wrote'][:, :wp].sum()) for i in range(len(mem.banks))))
    del model
    torch.cuda.empty_cache()
    # (2)-(4) on synthetic chunks through the installed module (its weights perturbed so nothing is zero)
    torch.manual_seed(3)
    with torch.no_grad():
        for p in mem.parameters():
            p.add_(0.05 * torch.randn_like(p))
    w_, nB, L = mem.window, 3, 40
    params = [mem.banks[0].W1.weight, mem.banks[0].phi_k[0].weight, mem.banks[0].phi_v.weight, mem.banks[0].w_head.weight,
              mem.banks[0].W2_0]

    def synth(Lx, seed):
        g = torch.Generator(device=DEV).manual_seed(seed)
        pos = torch.randint(-12, 13, (nB, Lx, 2), device=DEV, generator=g)
        h = torch.randn(nB, Lx, NT, mem.width, device=DEV, generator=g)
        fix = torch.randint(1, 8, (nB, Lx, 2), device=DEV, generator=g)
        return pos, h, fix

    def case(Lc, n_carry, seed, grads=True):
        """Stream 0: a carried episode throughout; stream 1: carried, then a new episode halfway; stream 2: padding,
        then an episode new to the stream. Streams 0 and 1 carry n_carry earlier writes (Eq. 4 in fp32, symmetrised:
        how the state is produced) and the previous chunk's pending frames."""
        js, E = Lc - CTX_P, w_ + Lc
        pos, h, fix = synth(Lc + w_, seed)
        uid = torch.full((nB, Lc), 7, dtype=torch.long, device=DEV)
        uid[1, Lc // 2:] = 8
        valid = torch.ones(nB, Lc, dtype=torch.bool, device=DEV)
        valid[2, :3] = False
        uid[2] = 9
        uid[2, :3] = 0
        st = mem.empty(nB)
        with torch.no_grad():
            kk = mem.feature(0, torch.randint(-12, 13, (nB, n_carry, 2), device=DEV))
            vv = torch.randn(nB, n_carry, mem.dv, device=DEV)
            P, Wd = st['P'][:, 0].clone(), st['Wd'][:, 0].clone()           # P fp64, Wd fp32, as the state is kept
            for a in range(n_carry):
                ka = kk[:, a].double()
                Pp = (P @ ka[..., None])[..., 0]
                g = Pp / (1 + (ka * Pp).sum(-1))[:, None]
                Wd = Wd + (vv[:, a] - (Wd @ kk[:, a, :, None])[..., 0])[:, :, None] * g.float()[:, None, :]
                P = P - g[:, :, None] * Pp[:, None, :]
                P = 0.5 * (P + P.transpose(1, 2))
            st['P'][:, 0], st['Wd'][:, 0] = P, Wd
            st['uid'][:2] = 7
        wp = w_ + CTX_P                                                  # pending: the previous chunk's last window + P
        st['pend_ok'][:2, :w_] = True                                    # streams 0, 1: carried frames before the chunk
        st['pend_uid'][:2, :w_] = 7
        st['pend_ok'][:, w_:] = valid[:, :CTX_P]                         # every stream: its prefix frames (valid ones)
        st['pend_uid'][:, w_:] = uid[:, :CTX_P]
        st['pend_pos'][:] = pos[:, :wp]
        st['pend_fix'][:] = fix[:, :wp]
        st['pend_h'][:, 0] = h[:, :wp]
        eh = torch.cat([st['pend_h'][:, 0], h[:, wp:]], 1)
        efix = torch.cat([st['pend_fix'], fix[:, wp:]], 1)
        epos = torch.cat([st['pend_pos'], pos[:, wp:]], 1)
        eok = torch.cat([st['pend_ok'], valid[:, CTX_P:]], 1)
        euid = torch.cat([st['pend_uid'], uid[:, CTX_P:]], 1)
        stb = {'P': st['P'][:, 0], 'Wd': st['Wd'][:, 0], 'uid': st['uid']}

        def batched(eh_):
            keys = mem.feature(0, epos)
            vals = mem.value(0, eh_, efix)
            wts = mem.weight(0, vals)
            nxt = torch.arange(E, device=DEV) + 1
            jx = nxt.clamp(max=Lc - 1)
            wrote = eok & (nxt < Lc)[None] & valid[:, jx] & (uid[:, jx] == euid)
            m, snap = mem.solve(0, keys, vals, wts, wrote, euid, uid, valid, stb, mem.feature(0, pos[:, w_:]), valid, js)
            return m, snap, keys, vals, wts

        with torch.enable_grad() if grads else torch.no_grad():         # the fp64 reference's graph grows with the
            m_b, snap_b, keys, vals, wts = batched(eh)                   # chunk: gradients only at training length,
            if grads:                                                    # on the GPU (never on the CPU: 11-28 freeze)
                gb = torch.autograd.grad(m_b.square().sum(), params, retain_graph=True)   # keys / values / weights feed both
            m_r, snap_r = reference(mem, 0, keys, vals, wts, eok, euid, uid, valid, stb, mem.feature(0, pos[:, w_:]), js)
            gr = torch.autograd.grad(m_r.square().sum(), params) if grads else None
        out = {'read_rel_err': rel(m_b, m_r), 'read_rel_err_per_stream': [rel(m_b[i], m_r[i]) for i in range(nB)],
               'state_P_rel_err': rel(snap_b['P'], snap_r['P']), 'state_Wd_rel_err': rel(snap_b['Wd'], snap_r['Wd']),
               'state_uid': [snap_b['uid'].tolist(), snap_r['uid'].tolist()]}
        if grads:
            out['grad_rel_err'] = {n_: rel(a, b) for n_, a, b in zip(('W1', 'phi_k0', 'phi_v', 'w_head', 'W2_0'), gb, gr)}
        return out, batched, eh, m_b.detach()

    res['2_chunk_40_carry_30'], batched, eh, m_b = case(L, 30, 11)
    torch.cuda.empty_cache()
    res['2_chunk_72_carry_400'] = case(64 + CTX_P, 400, 12)[0]          # the 64-step training chunk
    torch.cuda.empty_cache()
    res['2_chunk_264_carry_400_no_grad'] = case(256 + CTX_P, 400, 13, grads=False)[0]
    torch.cuda.empty_cache()
    with torch.no_grad():
        j0 = 15                                                          # chunk frame 15 = ext 19
        eh2 = eh.clone()
        eh2[:, w_ + j0] += 3.0
        d_ = (batched(eh2)[0] - m_b).abs().amax(-1)[0]                  # stream 0 (one episode)
        res['3_first_changed_frame'] = int((d_ > 1e-6 * float(m_b.abs().max())).nonzero().min())
        res['3_expected_first_changed'] = j0 + w_ + 1
        Lg = 2 * L - CTX_P                                               # (4) one chain against two chunks with the overlap
        pg, hg, fg = synth(Lg, 21)
        ug = torch.full((nB, Lg), 7, dtype=torch.long, device=DEV)
        vg = torch.ones(nB, Lg, dtype=torch.bool, device=DEV)

        def run_chain(st0, sl, reencode=False):
            hs = hg[:, sl].clone()
            if reencode:                                                 # the prefix as the next chunk re-encodes it
                hs[:, :CTX_P] += 0.5 * torch.randn_like(hs[:, :CTX_P])
            run = {'state': st0, 'pos': pg[:, sl], 'fix': fg[:, sl], 'uid': ug[:, sl], 'valid': vg[:, sl], 'rvalid': vg[:, sl],
                   'js': (sl.stop - sl.start) - CTX_P, 'bank': [None] * len(mem.banks)}
            outs = [mem.layer(i, hs, run) for i in range(len(mem.banks))]
            return outs, mem.next_state(run)

        st0 = mem.empty(nB)
        st0['uid'][:] = 7
        full, _ = run_chain(st0, slice(0, Lg))
        _, mid = run_chain(st0, slice(0, L))
        second, _ = run_chain(mid, slice(L - CTX_P, Lg), reencode=True)
        res['4_carry_vs_one_chain_rel_err_prefix_reencoded'] = max(rel(second[i], full[i][:, L - CTX_P:]) for i in range(len(mem.banks)))
    (OUT / 'parity.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'parity':
        parity()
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
        P1 = {'updates_64': 12500, 'updates_256': 3125}                    # P1: half the 25.6 M frames at each chunk length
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
    elif cmd == 'eval-smoke':                                            # the evaluator end to end on 3 chunks (1 scored);
        CFG['eval']['chunks'] = 3                                        # 'opened': the start with its gates opened, so
        opened = len(sys.argv) > 2 and sys.argv[2] == 'opened'           # the modes must differ
        if opened:
            load_ = load
            def load(weights):                                           # noqa: F811 (the smoke's variant)
                model, cfg, saved = load_(weights)
                torch.manual_seed(4)
                with torch.no_grad():
                    for b in model.denoiser.t3.banks:
                        b.gate.fill_(0.05)
                        b.W2_0.normal_(0, 0.02)
                return model, cfg, saved
        evaluate('start', 'smoke_opened' if opened else 'smoke')
