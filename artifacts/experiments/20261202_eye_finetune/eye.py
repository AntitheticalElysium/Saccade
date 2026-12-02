"""The learned eye fine-tuned into P1.5 (PLAN.md, config.yaml).

A look token inside the denoiser reads the physical half of the frame's context-role pass and of its temporal window
(Dreamer 4 §3.3: agent tokens read every modality, nothing reads them back) and scores the 49 windows. A sequential,
no-gradient look pass over each chunk chooses every new frame's window, takes the crop, and advances the belief; the
information drive (20261123_look_information) is the L2 distance between the corrected beliefs after the real crop and
after the same window at the periphery's acuity, normalised as DreamerV3's returns (without its floor of 1) and
learned by REINFORCE on the executed policy. The world then trains on P1's losses at the chosen windows, unchanged.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261202_eye_finetune.eye
        check                           CPU parity and gradient-boundary checks (no GPU)
        train <arm> <updates>           arm: eye | chooser (the matched continuation with P1.5's chooser)
        monitor <ckpt|start> <label>    the fixed P1 monitor
        readout <ckpt> <label>          the eye's window distribution by category on labelled DEV episodes
"""
import contextlib
import copy
import dataclasses
import importlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

ARGS = sys.argv[1:]
if __name__ == '__main__':
    sys.argv = sys.argv[:1]                                              # the imported runners parse arguments at import
T3 = importlib.import_module('artifacts.experiments.20261128_t3_finetune.t3')
from saccade import chooser as C, data as D, model as M, train as TR   # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CFG = yaml.safe_load((HERE / 'config.yaml').read_text())
OUT = HERE / 'run'
DEV = T3.DEV


# ---------------------------------------------------------------- the look token

class Look(nn.Module):
    """The look token's input (Dreamer 4's agent base) and its MLP head over the 49 windows (zero last layer: uniform)."""

    def __init__(self, width):
        super().__init__()
        c = CFG['look']
        with torch.random.fork_rng(devices=[]):                          # its own draws: P1.5's parameters untouched
            torch.random.default_generator.manual_seed(c['init_seed'])
            self.base = nn.Parameter(torch.randn(width) * c['init_std'])
            self.head = nn.Sequential(nn.Linear(width, c['head_hidden']), nn.GELU(), nn.Linear(c['head_hidden'], 49))
        if c['head_zero_init']:
            nn.init.zeros_(self.head[2].weight), nn.init.zeros_(self.head[2].bias)


def install(model, cfg):
    model.denoiser.look = Look(model.denoiser.W).to(DEV)
    return model.denoiser.look


def look_logits(den, kept, cache_kv, cond, t):
    """The look token through every block, as one more token of the frame's physical pass that only it reads.
    kept: Denoiser.step's per-block keys / values (spatial: the physical tokens' [B, 1, H, 86, hd]; temporal: the frame's
    [B, 1, H, n, hd]); cache_kv: the temporal layers' committed frames [B, F, H, n, hd] (or None); cond: the physical
    conditioning [B, 1, W]; t: the frame's temporal position (Denoiser.step's cache['t']). The world's keys and values are
    read detached; gradient reaches the look token, its head and the shared weights along the look's own path."""
    look = den.look
    B = cond.shape[0]
    x = look.base.expand(B, 1, 1, -1)                                    # [B, 1 frame, 1 token, W], fp32 as the world's tokens
    zero = torch.zeros(B, 1, 1, den.hd // 2, device=cond.device)          # no spatial position (as lighting and memory)
    ang_t = torch.full((B, 1, 1, 1), float(t), device=cond.device) * den.f_time
    i = 0
    for j, blk in enumerate(den.blocks):
        sh1, sc1, g1, sh2, sc2, g2 = blk.mod(F.silu(cond)).unsqueeze(2).chunk(6, -1)
        h = blk.n1(x) * (1 + sc1) + sh1
        if blk.temporal:
            q, k, v = blk.attn.project(h, ang_t)
            kc, vc = kept[j]
            k0, v0 = cache_kv[i]
            i += 1
            if k0 is not None:
                kc, vc = torch.cat([k0, kc], 1), torch.cat([v0, vc], 1)
            kw, vw = (z.index_select(-2, den.phys).permute(0, 2, 1, 3, 4).flatten(2, 3) for z in (kc, vc))
        else:
            q, k, v = blk.attn.project(h, zero)
            kw, vw = (z[:, 0] for z in kept[j])
        kw, vw = torch.cat([kw.detach(), k[:, 0]], -2), torch.cat([vw.detach(), v[:, 0]], -2)
        o = F.scaled_dot_product_attention(q[:, 0], kw, vw)
        x = x + g1 * blk.attn.out(o.transpose(1, 2).flatten(-2))[:, None]
        x = x + g2 * blk.mlp(blk.n2(x) * (1 + sc2) + sh2)
    return look.head(den.final_norm(x)[:, 0, 0]).float()


def executed(logits):
    f = CFG['look']['uniform_floor']
    return (1 - f) * logits.softmax(-1) + f / 49


# ---------------------------------------------------------------- the sequential look pass

FAST = dict(world=False, crops=False, mamba=False)   # Codex's exact optimisations (12-02), each enabled by the preflight


def blurred(frames, acuity):
    """Each 7 x 7 cell pooled to the periphery's acuity (rounded, as Perception does) and upsampled back (nearest):
    20261123_gaze_decision_value.decision_value.blurred, which the information drive was measured with."""
    lead = frames.shape[:-3]
    f = frames.reshape(-1, 9, 7, 9, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7).float()
    f = F.interpolate(torch.round(F.adaptive_avg_pool2d(f, acuity)), size=(7, 7), mode='nearest')
    f = f.reshape(-1, 9, 9, 3, 7, 7).permute(0, 1, 4, 2, 5, 3).reshape(-1, 63, 63, 3)
    return f.round().clamp(0, 255).to(torch.uint8).reshape(*lead, 63, 63, 3)


def blurred_crop(crops, acuity):
    """blurred() on the window's nine cells only (crops [n, 21, 21, 3]; the window is cell-aligned)."""
    n = crops.shape[0]
    f = crops.reshape(n, 3, 7, 3, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7).float()
    f = F.interpolate(torch.round(F.adaptive_avg_pool2d(f, acuity)), size=(7, 7), mode='nearest')
    f = f.reshape(n, 3, 3, 3, 7, 7).permute(0, 1, 4, 2, 5, 3).reshape(n, 21, 21, 3)
    return f.round().clamp(0, 255).to(torch.uint8)


def periphery(perc, frames):
    """Perception.forward's window-independent part (lighting and periphery), line for line."""
    lead, f = frames.shape[:-3], frames.reshape(-1, 63, 63, 3)
    x = f.float() / 255
    v = M.out_map(perc.light(torch.cat([x.mean((1, 2)), x.std((1, 2))], -1)), perc.s)
    cells = f.reshape(-1, M.GRID, M.CELL, M.GRID, M.CELL, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, M.CELL, M.CELL).float()
    cells = torch.round(F.adaptive_avg_pool2d(cells, perc.acuity)) if perc.acuity < M.CELL else cells
    h = cells.reshape(len(f), M.N, -1) / 127.5 - 1
    for layer, film in zip(perc.p_layers, perc.film):
        gain, shift = film(v).unsqueeze(1).chunk(2, -1)
        h = F.gelu(layer(h)) * (1 + gain) + shift
    p = M.out_map(perc.p_out(h), perc.s)
    return p.reshape(*lead, M.N, -1), v.reshape(*lead, -1)


def fovea(perc, crops):
    """Perception.forward's fovea on crops [n, 21, 21, 3] -> glimpse tokens [n, 9, Cg], line for line."""
    c = crops.permute(0, 3, 1, 2).float() / 127.5 - 1
    return M.out_map(perc.fovea(c).flatten(2).transpose(1, 2), perc.s)


@contextlib.contextmanager
def glimpse_queries_skipped():
    """In the look's pass no output of a glimpse query is read (physical tokens never read glimpse keys), so their
    attention returns zeros (Codex's audit, 12-02: logits, fixations, physical K/V and gradients bit-equal)."""
    original = F.scaled_dot_product_attention

    def sdpa(q, k, v, *a, **kw):
        return torch.zeros_like(q) if q.shape[-2] == M.G else original(q, k, v, *a, **kw)
    F.scaled_dot_product_attention = sdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def world_step(den, x, code, prev_action, memory, fix, cache):
    """The frame's context-role pass up to what the look reads: every block's physical keys / values (and the frame's
    keys / values to commit). Native: Denoiser.step. FAST['world'] (Codex, 12-02): one conditioning for both groups (as
    in a context pass, where both codes are equal), no glimpse attention, and the last block stops after its keys /
    values; the native token layout is kept. Returns (kept per block, keys / values per temporal layer, condition)."""
    if not FAST['world']:
        kept = []
        _, new = den.step(x, code, prev_action, memory, fix, cache, kept)
        return kept, new, den.conds(code, prev_action)[0]
    tok, ang = den.embed(x, memory, fix)
    c = den.cond(code, prev_action)
    ang_t = torch.full((tok.shape[0], 1, 1), float(cache['t']), device=tok.device) * den.f_time
    kept, new, i = [], [], 0
    with glimpse_queries_skipped():
        for j, blk in enumerate(den.blocks):
            if j == len(den.blocks) - 1:
                sh1, sc1 = blk.mod(F.silu(c)).unsqueeze(2).chunk(6, -1)[:2]
                h = blk.n1(tok) * (1 + sc1) + sh1
                _, k, v = blk.attn.project(h, ang_t[:, :, None].expand(-1, -1, tok.shape[2], -1) if blk.temporal else ang)
                kv = (k, v) if blk.temporal else (k.index_select(-2, den.phys), v.index_select(-2, den.phys))
            elif blk.temporal:
                tok, kv = blk(tok, c, ang_t, None, cache['kv'][i], den.phys)
            else:
                tok, kv = blk(tok, c, ang, None, None, den.phys)
            kept.append(kv)
            if blk.temporal:
                new.append(kv)
                i += 1
    return kept, new, c


@contextlib.contextmanager
def fixed_mamba():
    """Mamba-3 with one known two-token segment per lane (20261123_step_costs.streaming_perf.fixed_forward, its
    FP32 angle carry included): no nonzero / Boolean bookkeeping. Episode starts zero the lane's carry first."""
    SP = importlib.import_module('artifacts.experiments.20261123_step_costs.streaming_perf')
    original = M.FunctionalMamba3.forward
    M.FunctionalMamba3.forward = SP.fixed_forward
    try:
        yield
    finally:
        M.FunctionalMamba3.forward = original


def belief_step(model, tok, carry, reset):
    """Mamba over each lane's [percept, action] tokens from its carry; `reset` lanes start an episode."""
    if not FAST['mamba']:
        return model.belief(tok, carry, reset.long()[:, None].expand(-1, tok.shape[1]))
    keep = lambda z: torch.where(reset.view(-1, *[1] * (z.dim() - 1)), torch.zeros_like(z), z)
    carry = tuple(type(c)(*(keep(getattr(c, f.name)) for f in dataclasses.fields(c))) for c in carry)
    with fixed_mamba():
        return model.belief(tok, carry)


def doubled(carry):
    return tuple(type(c)(*(torch.cat([getattr(c, f.name)] * 2) for f in dataclasses.fields(c))) for c in carry)


def halved(carry, n):
    return tuple(type(c)(*(getattr(c, f.name)[:n] for f in dataclasses.fields(c))) for c in carry)


def grouped_step(den, x, code, prev_action, memory, fix, cache, counts, look_t=None, grad=False):
    """world_step for one frame per stream, each stream reading only its own episode's committed frames: the newest
    counts[b] of the cache (the chunked form's episode mask, as s1.one_step groups by context length). With look_t, also
    the look token's logits (with gradient when `grad`). Returns (this frame's keys / values, logits)."""
    groups = [(c, np.flatnonzero(counts == c)) for c in np.unique(counts)]
    F_ = 0 if cache['kv'][0][0] is None else cache['kv'][0][0].shape[1]
    results = []
    for c, rows in groups:
        r = torch.as_tensor(rows, device=x[0].device)
        if c == F_ and len(rows) == len(counts):
            sub, pick = cache, lambda z: z
        else:
            pick = lambda z: z if z is None else z[r]
            sub = {'t': cache['t'], 'kv': [(None, None) if c == 0 else (k0[r][:, F_ - c:], v0[r][:, F_ - c:])
                                           for k0, v0 in cache['kv']]}
        with torch.no_grad():
            kept, new, cond = world_step(den, tuple(pick(z) for z in x), pick(code), pick(prev_action),
                                         tuple(pick(z) for z in memory), pick(fix), sub)
        logits = None
        if look_t is not None:
            with torch.set_grad_enabled(grad):
                logits = look_logits(den, kept, sub['kv'], cond, look_t)
        results.append((r, new, logits))
    if len(results) == 1:
        return results[0][1:]
    B = len(counts)

    def merge(parts):
        y = torch.zeros((B, *parts[0].shape[1:]), dtype=parts[0].dtype, device=parts[0].device)
        for (r, *_), p in zip(results, parts):
            y[r] = p
        return y
    new = [tuple(merge([res[1][layer][i] for res in results]) for i in range(2)) for layer in range(len(results[0][1]))]
    logits = None
    if look_t is not None:
        logits = torch.cat([res[2] for res in results])[torch.argsort(torch.cat([res[0] for res in results]))]
    return new, logits


class Clock:
    """Per-component wall time with CUDA synchronisation (only when profiling)."""

    def __init__(self, on):
        self.on, self.t, self.parts = on, None, {}

    def __call__(self, name=None):
        if not self.on:
            return
        torch.cuda.synchronize()
        now = time.perf_counter()
        if name is not None and self.t is not None:
            self.parts[name] = self.parts.get(name, 0.0) + now - self.t
        self.t = now


class Eye:
    """The sequential look pass over one chunk as a resumable state: the carried state at the chunk's start (Mamba carry,
    predicted beliefs of the prefix frames and of frame `prefix`, the record's state before frame 0), then look() /
    act() frame by frame (the belief carries each glimpse into the next look). fork() branches it."""

    def __init__(self, model, cfg, chunk, carry, cache_b, record, seed, prefix, profile=False):
        self.model, self.cfg, self.den, self.prefix = model, cfg, model.denoiser, prefix
        self.clock = Clock(profile)
        self.clock()
        c = self.c = TR.tensors(chunk, DEV)
        self.first, self.valid = c['first'], c['valid']
        self.first_np, self.valid_np = np.asarray(chunk['first']), np.asarray(chunk['valid'])
        self.B, self.L = self.first.shape
        k, tc = self.den.k_max, cfg['edm']['shortcut']['context_signal']
        self.tau = tc / k
        self.code = torch.full((self.B, 1), M.shortcut_code(tc, k.bit_length() - 1, k), device=DEV)
        self.gen = torch.Generator(device=DEV).manual_seed(int(seed) * 1_000_003 + CFG['look']['context_seed'])
        self.draw = torch.Generator(device=DEV).manual_seed(int(seed) * 1_000_003 + CFG['look']['gaze_seed'])
        self.centres = C.CENTRES.to(DEV)
        assert model.record is not None and not model.record.fovea, 'P1.5: the record reads only the periphery'
        with torch.no_grad(), TR.autocast(DEV, cfg):
            if FAST['crops']:
                self.p, self.v = periphery(model.perception, c['frames'])
            else:
                Pall = model.perception(c['frames'], c['fixation'])
                self.p, self.v, self.g_seen = Pall.p, Pall.v, Pall.g
                self.blur = blurred(c['frames'][:, prefix:], model.perception.acuity)
            self.rin, self.rst = model.record.scan(model.record.input(self.p), self.first, record)
        self.clock('perceive_record')
        self.zeros_g = torch.zeros((self.B, 1, M.G, model.perception.fovea[-1].out_channels), device=DEV)
        self.dcache, self.counts = self.den.new_cache(), np.zeros(self.B, int)
        with torch.no_grad(), TR.autocast(DEV, cfg):                    # the prefix enters the context as it was seen
            for t in range(prefix):
                self.counts[self.first_np[:, t] | ~self.valid_np[:, t]] = 0
                bp = cache_b[:, t] * (~self.first[:, t])[:, None]
                g = self.zeros_g if FAST['crops'] else self.g_seen[:, t:t + 1]   # glimpse keys are never read here
                x = (self.noisy(self.p[:, t:t + 1]), self.noisy(g), self.noisy(self.v[:, t:t + 1]))
                new, _ = grouped_step(self.den, x, self.code, c['prev_action'][:, t:t + 1],
                                      (model.belief.memory(bp[:, None]), self.rin[:, t:t + 1]), c['fixation'][:, t:t + 1],
                                      self.dcache, self.counts)
                self.dcache = self.den.commit(self.dcache, new)
                self.counts = np.where(self.valid_np[:, t], np.minimum(self.counts + 1, self.den.window), 0)
        self.clock('prefix_context')
        self.carry, self.bp, self.t = carry, cache_b[:, prefix], prefix

    def noisy(self, z):
        return (1 - self.tau) * torch.randn(z.shape, device=DEV, generator=self.gen) + self.tau * z

    def fork(self):
        twin = copy.copy(self)
        twin.counts, twin.dcache = self.counts.copy(), dict(self.dcache)
        twin.gen, twin.draw = torch.Generator(device=DEV), torch.Generator(device=DEV)
        twin.gen.set_state(self.gen.get_state())
        twin.draw.set_state(self.draw.get_state())
        twin.clock = Clock(False)
        return twin

    def look(self, learn):
        """The look token's logits at frame self.t (with gradient when `learn`)."""
        t, c = self.t, self.c
        self.counts[self.first_np[:, t] | ~self.valid_np[:, t]] = 0
        with TR.autocast(DEV, self.cfg):
            with torch.no_grad():
                bpt = self.bp * (~self.first[:, t])[:, None]
                memory = (self.model.belief.memory(bpt[:, None]), self.rin[:, t:t + 1])
                g = self.zeros_g if FAST['crops'] else torch.zeros_like(self.g_seen[:, :1])
                x = (self.noisy(self.p[:, t:t + 1]), g, self.noisy(self.v[:, t:t + 1]))
            self.new, logits = grouped_step(self.den, x, self.code, c['prev_action'][:, t:t + 1], memory,
                                            c['fixation'][:, t:t + 1], self.dcache, self.counts, look_t=self.dcache['t'],
                                            grad=learn)
        self.clock('world_and_look')
        return logits

    @torch.no_grad()
    def act(self, logits, forced=None):
        """Draw the window from the executed policy (or take `forced`), commit the frame, acquire the real and the
        periphery-acuity crop, step the belief. Returns (choice, policy, reward, corrected beliefs real / blurred)."""
        t, c, B = self.t, self.c, self.B
        pi = executed(logits.detach())
        u = torch.rand(B, 1, device=DEV, generator=self.draw, dtype=torch.float64)
        choice = torch.searchsorted(pi.double().cumsum(-1), u).squeeze(-1).clamp(max=48) if forced is None else forced
        fix = self.centres[choice]
        self.dcache = self.den.commit(self.dcache, self.new)
        self.counts = np.where(self.valid_np[:, t], np.minimum(self.counts + 1, self.den.window), 0)
        with TR.autocast(DEV, self.cfg):
            if FAST['crops']:
                real = M.crop(c['frames'][:, t], fix)
                g2 = fovea(self.model.perception, torch.cat([real, blurred_crop(real, self.model.perception.acuity)]))[:, None]
            else:
                both = torch.cat([c['frames'][:, t], self.blur[:, t - self.prefix]])[:, None]
                g2 = self.model.perception(both, fix.repeat(2, 1)[:, None]).g
            self.clock('crops')
            P2 = M.Percept(self.p[:, t:t + 1].repeat(2, 1, 1, 1), g2, self.v[:, t:t + 1].repeat(2, 1, 1),
                           fix.repeat(2, 1)[:, None])
            emb = self.model.belief.percept_embed(P2, self.rst[:, t:t + 1].repeat(2, 1, 1, 1))
            tok = self.model.belief.tokens(emb, c['reward'][:, t:t + 1].repeat(2, 1), c['terminated'][:, t:t + 1].repeat(2, 1),
                                           c['action'][:, t:t + 1].repeat(2, 1))
            y, carry2 = belief_step(self.model, tok, doubled(self.carry), self.first[:, t].repeat(2))
            b = y[:, 0].float()
            reward = (b[:B] - b[B:]).norm(dim=-1)
            self.carry, self.bp = halved(carry2, B), y[:B, 1]
        self.clock('belief')
        self.t += 1
        return choice, pi, reward, b


def look_pass(model, cfg, chunk, carry, cache_b, record, seed, prefix, learn, profile=False, keep_beliefs=False):
    """Every new frame's window chosen by the eye. Writes chunk['fixation'][:, prefix:]. Returns the rewards [B, T], the
    executed log-probabilities of the chosen windows [B, T] (with gradient when `learn`), the policies [B, T, 49], the
    choices [B, T], the periphery / lighting [B, L, ...], the profile, and (keep_beliefs) the corrected beliefs."""
    eye = Eye(model, cfg, chunk, carry, cache_b, record, seed, prefix, profile)
    rewards, logps, policies, choices, beliefs = [], [], [], [], []
    for t in range(prefix, eye.L):
        logits = eye.look(learn)
        choice, pi, reward, b = eye.act(logits)
        logps.append(executed(logits).gather(1, choice[:, None]).squeeze(1).log())
        rewards.append(reward), policies.append(pi), choices.append(choice)
        if keep_beliefs:
            beliefs.append(b)
    chosen = torch.stack(choices, 1)
    chunk['fixation'][:, prefix:] = eye.centres[chosen].cpu().numpy()
    out = (torch.stack(rewards, 1), torch.stack(logps, 1), torch.stack(policies, 1), chosen, eye.p.float(), eye.v.float(),
           eye.clock.parts)
    return out + ((torch.stack(beliefs, 1), eye.carry),) if keep_beliefs else out


class Moments:
    """DreamerV3's percentile normaliser (embodied.jax.Normalize 'perc', debiased) and a running mean baseline. As Codex
    proposed (12-02): the first batch initialises the statistics; later batches are normalised with the statistics of
    the batches before them, then update them."""

    def __init__(self):
        d = CFG['drive']
        self.rate, self.limit, self.q = d['rate'], d['limit'], [p / 100 for p in d['percentiles']]
        self.lo = self.hi = self.mean = self.corr = 0.0

    def update(self, x):
        r, x = self.rate, x.float()
        lo, hi = torch.quantile(x, torch.tensor(self.q, device=x.device)).tolist()
        self.lo, self.hi = (1 - r) * self.lo + r * lo, (1 - r) * self.hi + r * hi
        self.mean, self.corr = (1 - r) * self.mean + r * float(x.mean()), (1 - r) * self.corr + r

    def stats(self):
        corr = 1.0 / max(self.rate, self.corr) if CFG['drive']['debias'] else 1.0
        return self.mean * corr, max(self.limit, (self.hi - self.lo) * corr)

    def advantages(self, rewards):
        if self.corr == 0.0:
            self.update(rewards)
            mean, scale = self.stats()
        else:
            mean, scale = self.stats()
            self.update(rewards)
        adv = (rewards - mean) / scale
        clip = CFG['drive']['clip']
        rate = float((adv.abs() > clip).float().mean()) if clip is not None else 0.0
        return (adv.clamp(-clip, clip) if clip is not None else adv), mean, scale, rate

    def state(self):
        return dict(lo=self.lo, hi=self.hi, mean=self.mean, corr=self.corr)


# ---------------------------------------------------------------- training (both arms, one loop)

def new_lr(u, updates):
    o = CFG['optim']
    peak, wu, fl = o['backbone_lr'] * o['new_lr_multiplier'], o['warmup_updates'], o['new_lr_floor']
    if u <= wu:
        return peak * u / wu
    return peak * (fl + (1 - fl) * 0.5 * (1 + np.cos(np.pi * (u - wu) / max(updates - wu, 1))))


def norm(gs):
    gs = [g for g in gs if g is not None]
    return float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.float()) for g in gs]))) if gs else 0.0


def eye_update(model, cfg, chunk, stream, ctrl, carry, cache, record, update, moments, P, look_ids, world_ids, profile):
    """The eye arm's look pass and look loss (its backward runs here, before the world's); sets the gaze forecast's
    teacher. Returns the log record and a snapshot of the look loss's gradients (to separate the two norms)."""
    rec, tick = {}, time.time()
    rew, logp, pi, chosen, p, v, parts = look_pass(model, cfg, chunk, carry, cache, record, update, P, True, profile)
    torch.cuda.synchronize()
    rec['look_pass_s'] = time.time() - tick
    if profile:
        rec['look_parts_s'] = parts
    for i, hist in enumerate(stream.hist):                              # these frames become later chunks' prefixes as seen
        stream.hist[i] = [(*r[:3], *map(int, chunk['fixation'][i, -len(hist) + j])) for j, r in enumerate(hist)]
    ok = torch.as_tensor(chunk['valid'][:, P:], device=DEV)
    adv, mean, scale, clipped = moments.advantages(rew[ok])
    full = torch.zeros_like(rew)
    full[ok] = adv
    loss = -(full.detach() * logp)[ok].mean() * CFG['drive']['weight']
    tick = time.time()
    loss.backward()
    torch.cuda.synchronize()
    rec['look_backward_s'] = time.time() - tick
    snapshot = {id(q): q.grad.detach().clone() for q in model.parameters() if q.grad is not None}
    rec['grad_gaze_look_params'] = norm([g for i, g in snapshot.items() if i in look_ids])
    rec['grad_gaze_shared'] = norm([g for i, g in snapshot.items() if i in world_ids])
    rec['grad_gaze_total'] = norm(list(snapshot.values()))
    ent = -(pi * pi.log()).sum(-1)[ok]
    rec.update(look_loss=float(loss), reward_mean=float(rew[ok].mean()), reward_p5_p95=torch.quantile(
        rew[ok].float(), torch.tensor([.05, .95], device=DEV)).tolist(), baseline=mean, scale=scale, clip_rate=clipped,
        adv_abs_mean=float(adv.abs().mean()), entropy=float(ent.mean()), entropy_uniform=float(np.log(49)),
        max_prob=float(pi.max(-1).values[ok].mean()), drive=moments.state())
    xx, y = C.inputs(p, v, chunk, P, cfg['fixation']['chooser']['history'])   # P1.5's gaze forecast keeps its inputs;
    eligible = ok.flatten() & (xx[2] >= 0)                                   # its teacher is now the eye
    ids = torch.where(eligible)[0]
    ctrl.pending, ctrl.teacher = (tuple(z.detach() for z in xx), y.detach(), ids), pi.flatten(0, 1)[ids].detach()
    return rec, snapshot


def train(arm, updates, smoke=False):
    """arm 'eye': the look pass chooses every window and learns from the drive; 'chooser': P1.5's chooser, unchanged
    (the matched continuation, also the matched no-memory control of the 3,000-update memory fine-tunes). Same start,
    stream, schedule, losses and seeds otherwise."""
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1' and arm in ('eye', 'chooser')
    out = OUT / (arm if not smoke else f'smoke_{arm}')
    out.mkdir(parents=True, exist_ok=True)
    if arm == 'eye':
        set_fast(out)
    saves = set(CFG['train']['saves']) if not smoke else set()
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    steps, P = CFG['train']['chunk_steps'], cfg['data']['context_prefix']
    T3.CFG['optim']['weight_decay'] = CFG['optim']['weight_decay']
    with tempfile.TemporaryDirectory(prefix='eye-', dir=str(out)) as scratch:
        model, opt, stream, ctrl, carry, cache, record, micro, new = T3.build(saved, cfg, scratch, steps, install)
        look_ids = {id(p) for p in new}
        world_ids = {id(p) for n, p in model.named_parameters() if n.startswith('denoiser.blocks.')}
        base, world_seed = saved['state']['update'], saved['world_seed']
        d = cfg['data']
        rows_all = np.array_split(np.arange(d['streams']), micro)
        moments, log = Moments(), []
        print('arm', arm, 'start update', base, 'look params', sum(p.numel() for p in new), 'micro', micro, 'fast', FAST,
              flush=True)
        for u in range(1, updates + 1):
            torch.cuda.synchronize()
            tick = time.time()
            update = base + u
            chunk = stream.next(steps)
            for g in opt.param_groups:
                if not g['continued']:
                    g['lr'] = new_lr(u, updates)
            boot = TR.bootstrap_rows(cfg, world_seed, update)
            fw = np.random.default_rng([cfg['heads']['forecast']['seed'], world_seed, update]).integers(49, size=(d['streams'], steps))
            opt.zero_grad(set_to_none=True)
            rec, snapshot = {'update': u}, {}
            if arm == 'chooser':
                ctrl.prepare(chunk, stream)
            else:
                profile = u == 1 or u % CFG['train']['profile_every'] == 0 or smoke
                r_, snapshot = eye_update(model, cfg, chunk, stream, ctrl, carry, cache, record, update, moments, P,
                                          look_ids, world_ids, profile)
                rec.update(r_)
            world_tick = time.time()
            logs = []
            for rows in rows_all:
                terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows),
                                                                cache[rows], None, cfg, boot[rows], update, fw[rows],
                                                                record[rows], TR.gaze_rows(ctrl, rows, steps))
                ((model.harmoniser(TR.groups(terms)) + terms['noise']) / micro).backward()
                M.carry_put(carry, rows, c_new)
                cache[rows], record[rows] = cache_new, rec_new
                logs.append({k_: float(v_.detach()) for k_, v_ in terms.items()})
            rec['grad_world'] = norm([q.grad - snapshot[id(q)] if id(q) in snapshot else q.grad for q in model.parameters()])
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optimizer']['grad_clip'], error_if_nonfinite=True))
            opt.step()
            if arm == 'chooser':
                ctrl.learn(int(chunk['valid'][:, P:].sum()))
            torch.cuda.synchronize()
            rec.update({k_: float(np.mean([l[k_] for l in logs])) for k_ in logs[0]}, grad_norm_total_preclip=gn,
                       world_s=time.time() - world_tick, sec_per_update=time.time() - tick,
                       peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, new_lr=new_lr(u, updates))
            if u == 1 or u % 10 == 0 or u == updates or smoke:
                log.append(rec)
                print(json.dumps(rec), flush=True)
                tmp = out / 'train_log.json.tmp'
                tmp.write_text(json.dumps(log, indent=1) + '\n')
                tmp.replace(out / 'train_log.json')
            if u in saves:
                path = out / f'model_{u}.pt'
                state = {'model': model.state_dict(), 'update': u, 'drive': moments.state(), 'fast': dict(FAST)}
                if arm == 'chooser':
                    state['controller'] = ctrl.state()
                torch.save(state, path.with_suffix('.pt.tmp'))
                path.with_suffix('.pt.tmp').replace(path)
                print('checkpoint saved', path, flush=True)


def set_fast(where):
    """The optimisations the paired preflight passed (run/preflight.json); none without it."""
    path = OUT / 'preflight.json'
    chosen = json.loads(path.read_text())['use'] if path.exists() else {}
    FAST.update({k: bool(chosen.get(k, False)) for k in FAST})
    (where / 'fast.json').write_text(json.dumps(FAST) + '\n')


# ---------------------------------------------------------------- the paired GPU preflight (Codex, 12-02)

def preflight(reps=3):
    """Each optimisation alone and all together against the native look pass on the same real chunk, weights and draws,
    with an opened gaze head and an episode start in the chunk: fixation trajectories, both drive branches, the carried
    belief, the look loss's gradients, the world's gradients and the clipped update; a native repeat gives the noise
    floor. Then warmed whole-update timings (look pass, look backward, world forward and backward). Rule, declared
    here: an optimisation is used iff the fixations are identical and every compared quantity differs from native by
    no more than max(1e-3 relative, twice the native repeat's difference)."""
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1'
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    steps, P = CFG['train']['chunk_steps'], cfg['data']['context_prefix']
    with tempfile.TemporaryDirectory(prefix='eye-preflight-', dir=str(OUT)) as scratch:
        model, opt, stream, ctrl, carry, cache, record, micro, new = T3.build(saved, cfg, scratch, steps, install)
        with torch.random.fork_rng(devices=[DEV]), torch.no_grad():     # open the head: genuine shared gradients
            torch.manual_seed(1202)
            model.denoiser.look.head[2].weight.normal_(0, 0.02)
        for _ in range(8):                                               # a chunk with an episode start among new frames
            chunk = stream.next(steps)
            if np.asarray(chunk['first'])[:, P:].any():
                break
        assert np.asarray(chunk['first'])[:, P:].any()
        rows_all = np.array_split(np.arange(cfg['data']['streams']), micro)
        update = saved['state']['update'] + 1
        boot = TR.bootstrap_rows(cfg, saved['world_seed'], update)
        fw = np.random.default_rng([cfg['heads']['forecast']['seed'], saved['world_seed'], update]).integers(49, size=(16, steps))

        def one(arm, timed=False):
            FAST.update(arm)
            ch = {k_: v_.copy() for k_, v_ in chunk.items()}
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t0 = time.time()
            rew, logp, pi, chosen, p, v, _, (beliefs, carry_end) = look_pass(model, cfg, ch, carry, cache, record, update,
                                                                             P, True, keep_beliefs=True)
            ok = torch.as_tensor(ch['valid'][:, P:], device=DEV)
            loss = -(((rew - 0.5) / 0.3).detach() * logp)[ok].mean()       # a fixed normalisation: isolates the pass
            loss.backward()
            gaze = {n: q.grad.detach().float().cpu() for n, q in model.named_parameters() if q.grad is not None}
            xx, y = C.inputs(p, v, ch, P, cfg['fixation']['chooser']['history'])
            ids = torch.where(ok.flatten() & (xx[2] >= 0))[0]
            ctrl.pending, ctrl.teacher = (tuple(z.detach() for z in xx), y.detach(), ids), pi.flatten(0, 1)[ids]
            torch.manual_seed(5), torch.cuda.manual_seed(5)
            for rows in rows_all:
                terms, *_ = TR.p1_losses(model, D.select(ch, rows), M.carry_rows(carry, rows), cache[rows], None, cfg,
                                         boot[rows], update, fw[rows], record[rows], TR.gaze_rows(ctrl, rows, steps))
                ((model.harmoniser(TR.groups(terms)) + terms['noise']) / micro).backward()
            total = {n: q.grad.detach().float().cpu() for n, q in model.named_parameters() if q.grad is not None}
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optimizer']['grad_clip']))
            torch.cuda.synchronize()
            seconds = time.time() - t0
            model.zero_grad(set_to_none=True)
            if timed:
                return seconds
            return dict(chosen=chosen, rew=rew, beliefs=beliefs, carry=carry_end, gaze=gaze, total=total, clip=gn,
                        logits=pi)

        def rel(a, b):
            return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))

        def compare(x, ref):
            return dict(fixations_identical=bool(torch.equal(x['chosen'], ref['chosen'])),
                        fixation_mismatches=int((x['chosen'] != ref['chosen']).sum()),
                        reward=rel(x['rew'], ref['rew']), beliefs=rel(x['beliefs'], ref['beliefs']),
                        carry=max(rel(getattr(a, f.name), getattr(b, f.name)) for a, b in zip(x['carry'], ref['carry'])
                                  for f in dataclasses.fields(a)),
                        policy=rel(x['logits'], ref['logits']),
                        gaze_gradient=rel(torch.cat([x['gaze'][n].flatten() for n in ref['gaze']]),
                                          torch.cat([ref['gaze'][n].flatten() for n in ref['gaze']])),
                        total_gradient=rel(torch.cat([x['total'][n].flatten() for n in ref['total']]),
                                           torch.cat([ref['total'][n].flatten() for n in ref['total']])),
                        clip_norm=abs(x['clip'] - ref['clip']) / ref['clip'])
        native = dict(world=False, crops=False, mamba=False)
        arms = {'native_repeat': native, 'world': dict(native, world=True), 'crops': dict(native, crops=True),
                'mamba': dict(native, mamba=True), 'all': dict(world=True, crops=True, mamba=True)}
        ref = one(native)
        report = {name: compare(one(arm), ref) for name, arm in arms.items()}
        floor = report['native_repeat']
        tol = {k_: max(1e-3, 2 * floor[k_]) for k_ in ('reward', 'beliefs', 'carry', 'policy', 'gaze_gradient',
                                                       'total_gradient', 'clip_norm')}
        passed = {name: r['fixations_identical'] and all(r[k_] <= tol[k_] for k_ in tol) for name, r in report.items()}
        use = {k_: passed[k_] for k_ in ('world', 'crops', 'mamba')}    # each that passed alone ...
        if sum(use.values()) > 1 and not passed['all']:                  # ... unless together they fail: then none
            use = {k_: False for k_ in use}
        timing = {}
        for name, arm in (('native', native), ('chosen', use)):
            one(arm, timed=True)
            timing[name] = [one(arm, timed=True) for _ in range(reps)]
        out = dict(chunk_has_reset=True, comparisons=report, tolerance=tol, passed=passed, use=use,
                   whole_update_seconds=timing, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    FAST.update(native)
    (OUT / 'preflight.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1), flush=True)


# ---------------------------------------------------------------- readings

def load(weights):
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    torch.manual_seed(0)
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(saved['model'])
    install(model, cfg)
    extra = {}
    if weights != 'start':
        extra = torch.load(weights, map_location=DEV, weights_only=False)
        state = extra['model']
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith('denoiser.t3.')}, strict=False)
        assert all(k in state for k in model.state_dict()), 'checkpoint lacks model parameters'
    return model.eval(), cfg, extra


def monitor(weights, label, smoke=False):
    model, cfg, _ = load(weights)
    split = D.load_split(cfg)
    result = TR.monitor(model, cfg, split['monitor'], 40 if smoke else CFG['eval']['monitor_windows'])
    (OUT / 'eval').mkdir(parents=True, exist_ok=True)
    (OUT / 'eval' / f'monitor_{label}.json').write_text(json.dumps(result, indent=1) + '\n')
    print(label, json.dumps({k: result[k] for k in ('g1', 'g1_by_level', 'windows')}), flush=True)


def readout_panel(cfg, smoke):
    S = importlib.import_module('saccade.eval.s1')
    G = importlib.import_module('saccade.eval.gates')
    S2 = importlib.import_module('artifacts.experiments.20261119_s2.s2')
    e = CFG['eval']
    labels = dict(np.load(S.LABELS / 's0_dev_labels.npz'))
    long_ = np.flatnonzero(labels['ep_T'] >= e['readout_frames'])
    ids = np.sort(np.random.default_rng(e['readout_seed']).choice(long_, 2 if smoke else e['readout_episodes'], replace=False))
    sub = S2.sublabels(labels, ids)
    return sub, S.episodes(sub), G.episode_grids(sub), np.r_[0, np.cumsum(sub['ep_T'] + 1)], (64 if smoke else e['readout_frames'])


def categories(grid_t):
    win, hud = C.WIN.numpy(), C.CENTRES.numpy()[:, 0] >= 6
    occ = np.concatenate([grid_t.reshape(63) > 0, np.zeros(18, bool)])
    cover = occ[win].any(-1)
    return cover & ~hud, ~cover & ~hud, hud


def summarise(rows, eps_of_row):
    """Lifts and masses by day and night (20261123_eye_drives' definitions)."""
    z = {k: np.asarray(v, dtype=float) for k, v in rows.items()}
    hud_share = (C.CENTRES.numpy()[:, 0] >= 6).mean()
    out = {}
    for period, m in (('day', z['night'] == 0), ('night', z['night'] == 1)):
        seen = m & (z['creature_share'] > 0)
        out[period] = {
            'frames': int(m.sum()), 'frames_with_creature': int(seen.sum()),
            'creature_mass_when_in_view': float(z['creature_mass'][seen].mean()),
            'creature_uniform_when_in_view': float(z['creature_share'][seen].mean()),
            'creature_lift': float((z['creature_mass'][seen] / z['creature_share'][seen]).mean()),
            'free_lift': float((z['free_mass'][m] / z['free_share'][m]).mean()),
            'hud_lift': float((z['hud_mass'][m] / hud_share).mean()),
            'argmax_on_creature_when_in_view': float(np.nanmean(z['argmax_creature'][seen])),
            'entropy': float(z['entropy'][m].mean()), 'entropy_uniform': float(np.log(49))}
        if 'reward' in z:
            out[period]['drive_by_chosen_category'] = {name: float(np.nanmean(np.where(z['chosen_cat'] == i, z['reward'], np.nan)[m]))
                                                       for i, name in enumerate(('creature', 'free', 'hud'))}
    return out


def policy_rows(rows, pi_t, grid_t, night):
    creature, free, hud = categories(grid_t)
    rows['creature_mass'].append(pi_t[creature].sum()), rows['creature_share'].append(creature.mean())
    rows['free_mass'].append(pi_t[free].sum()), rows['free_share'].append(free.mean())
    rows['hud_mass'].append(pi_t[hud].sum())
    rows['argmax_creature'].append(float(creature[pi_t.argmax()]) if creature.any() else np.nan)
    rows['night'].append(float(night))
    rows['entropy'].append(float(-(pi_t * np.log(pi_t)).sum()))
    return creature, free, hud


@torch.no_grad()
def readout(weights, label, smoke=False):
    """Where the gaze goes on labelled DEV episodes from their first frame (no learning), for the eye (its executed
    policy, the drive at its chosen windows) or, for a chooser-arm checkpoint, the continued chooser's policy on the
    same frames (Codex, 12-02): mass and lift on creature, entity-free and HUD windows, by day and night."""
    model, cfg, extra = load(weights)
    sub, eps, grids, so, n = readout_panel(cfg, smoke)
    keys = ('creature_mass', 'creature_share', 'free_mass', 'free_share', 'hud_mass', 'argmax_creature', 'night',
            'entropy', 'reward', 'chosen_cat')
    rows, ep_rows, pis, wins = {k: [] for k in keys}, [], [], []
    chooser = 'controller' in extra
    if chooser:
        scratch = tempfile.mkdtemp(prefix='readout-', dir=str(OUT))
        ctrl = C.Controller(model, cfg, scratch, DEV)
        ctrl.head.load_state_dict(extra['controller']['head'])
    P = cfg['data']['context_prefix']
    for a in range(0, len(eps), CFG['eval']['readout_batch']):
        batch = list(range(a, min(a + CFG['eval']['readout_batch'], len(eps))))
        chunk = D.gather(eps, [[(j, j + 1, t, 4, 4) for t in range(n)] for j in batch])
        B = len(batch)
        if chooser:                                                      # its policy rows: eligible frames t >= P
            ctrl.prepare(chunk, type('Hist', (), {'hist': [[] for _ in batch]})())
            xx, _, ids = ctrl.pending
            pi = np.full((B, n, 49), np.nan)
            ids_np = ids.cpu().numpy()
            pi[ids_np // (n - P), P + ids_np % (n - P)] = ctrl.teacher.cpu().numpy()
            ctrl.pending = None
            rew = chosen = None
        else:
            carry, cache_b, record = model.belief.initial(B, DEV), torch.zeros(B, 1, cfg['belief']['width'], device=DEV), \
                model.record.zero(B, DEV)
            rew, _, pi, chosen, *_ = look_pass(model, cfg, chunk, carry, cache_b, record, CFG['eval']['readout_seed'] + a, 0, False)
            pi, rew, chosen = pi.cpu().numpy(), rew.float().cpu().numpy(), chosen.cpu().numpy()
        for bi, j in enumerate(batch):
            for t in range(CFG['eval']['readout_skip'], n):
                if np.isnan(pi[bi, t]).any():
                    continue
                creature, free, hud = policy_rows(rows, pi[bi, t], grids[j]['grid'][t], sub['s_light'][so[j] + t] < 0.5)
                pis.append(pi[bi, t])
                if chosen is not None:
                    w = chosen[bi, t]
                    wins.append(w)
                    rows['chosen_cat'].append(0 if creature[w] else 2 if hud[w] else 1)
                    rows['reward'].append(rew[bi, t])
                else:
                    rows['chosen_cat'].append(np.nan), rows['reward'].append(np.nan)
                ep_rows.append(j)
    if chooser:
        rows.pop('reward'), rows.pop('chosen_cat')
    out = summarise(rows, ep_rows)
    night, pis = np.asarray(rows['night']), np.asarray(pis)            # by window (12-03): which windows, and their drive
    for period, m in (('day', night == 0), ('night', night == 1)):
        out[period]['mass_by_window'] = pis[m].mean(0).tolist() if m.any() else None
        if wins and m.any():
            w, r = np.asarray(wins)[m], np.asarray(rows['reward'])[m]
            out[period]['chosen_by_window'] = np.bincount(w, minlength=49).tolist()
            out[period]['drive_by_window'] = [float(r[w == k].mean()) if (w == k).any() else None for k in range(49)]
    out['policy'] = 'continued chooser' if chooser else 'eye'
    (OUT / 'eval').mkdir(parents=True, exist_ok=True)
    (OUT / 'eval' / f'readout_{label}.json').write_text(json.dumps(out, indent=1) + '\n')
    print(label, json.dumps(out), flush=True)


@torch.no_grad()
def habituation(weights, label, smoke=False, every=8, bootstrap=2000):
    """Does the eye lose interest in what it has just acquired (the user, 12-02)? At probe frames t on the readout panel,
    the eye's state is forked before its act: branch A takes the eye's own window w, branch B a window sharing no cell
    with w (uniform among those). Both then see the same real frame t + 1. Read in each branch: the policy's mass on w at
    t + 1, and the drive if w were looked at again at t + 1 (one more fork per branch). Habituation: mass_B - mass_A > 0,
    and the remaining information drive_B - drive_A > 0. Also w's log-odds under the learned softmax, B - A > 0 =
    habituation (12-03: a saturated softmax leaves the floored mass at 0.8041 or 0.0041, blind to graded change).
    Kept for analysis: the player didn't move between t and t + 1
    (Craftax's camera follows the player, so w shows the same world cells), split by w's category and by whether w's
    creature content changed. Episode-bootstrap 95% intervals."""
    model, cfg, _ = load(weights)
    sub, eps, grids, so, n = readout_panel(cfg, smoke)
    win = C.WIN.numpy()
    rows = []
    for a in range(0, len(eps), CFG['eval']['readout_batch']):
        batch = list(range(a, min(a + CFG['eval']['readout_batch'], len(eps))))
        chunk = D.gather(eps, [[(j, j + 1, t, 4, 4) for t in range(n)] for j in batch])
        B = len(batch)
        carry, cache_b, record = model.belief.initial(B, DEV), torch.zeros(B, 1, cfg['belief']['width'], device=DEV), \
            model.record.zero(B, DEV)
        eye = Eye(model, cfg, chunk, carry, cache_b, record, CFG['eval']['readout_seed'] + a, 0)
        rng = np.random.default_rng(CFG['eval']['readout_seed'] + 7 * a)
        for t in range(n - 1):
            logits = eye.look(False)
            probe = t >= 16 and t % every == 0
            if probe:
                before = eye.fork()
            choice, pi, _, _ = eye.act(logits)
            if not probe:
                continue
            w = choice.cpu().numpy()
            disjoint = [np.flatnonzero(~np.isin(win, win[wi]).any(-1)) for wi in w]
            other = torch.as_tensor([rng.choice(d) for d in disjoint], device=DEV)
            b_branch = before.fork()
            b_branch.act(logits, forced=other)
            a_branch = eye.fork()                                        # the trajectory continues untouched
            la, lb = a_branch.look(False), b_branch.look(False)
            ra = a_branch.act(la, forced=choice)[2]
            rb = b_branch.act(lb, forced=choice)[2]
            ma, mb = executed(la).gather(1, choice[:, None])[:, 0], executed(lb).gather(1, choice[:, None])[:, 0]
            odds = lambda lg: lg.float().gather(1, choice[:, None])[:, 0] - \
                lg.float().scatter(1, choice[:, None], float('-inf')).logsumexp(1)   # w's log-odds, learned softmax
            for bi, j in enumerate(batch):
                pos = sub['s_pos'][so[j] + t: so[j] + t + 2]
                creature_t, _, hud = categories(grids[j]['grid'][t])
                cells_t, cells_u = grids[j]['grid'][t].reshape(63), grids[j]['grid'][t + 1].reshape(63)
                wc = win[w[bi]]
                wc = wc[wc < 63]
                rows.append(dict(ep=j, t=t, static=bool((pos[0] == pos[1]).all()),
                                 category='creature' if creature_t[w[bi]] else 'hud' if hud[w[bi]] else 'free',
                                 changed=bool((cells_t[wc] != cells_u[wc]).any()),
                                 mass_a=float(ma[bi]), mass_b=float(mb[bi]), drive_a=float(ra[bi]), drive_b=float(rb[bi]),
                                 odds_a=float(odds(la)[bi]), odds_b=float(odds(lb)[bi])))
    frame = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    eps_u = np.unique(frame['ep'])
    boot = np.random.default_rng(1203).integers(len(eps_u), size=(bootstrap, len(eps_u)))

    def stat(mask, key):
        d = (frame[f'{key}_b'] - frame[f'{key}_a'])[mask]
        e = frame['ep'][mask]
        if not len(d):
            return None
        per = np.array([d[e == x].sum() for x in eps_u]), np.array([(e == x).sum() for x in eps_u])
        draws = per[0][boot].sum(1) / np.maximum(per[1][boot].sum(1), 1)
        return dict(n=int(mask.sum()), b_minus_a=float(d.mean()), ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
                    a_mean=float(frame[f'{key}_a'][mask].mean()), b_mean=float(frame[f'{key}_b'][mask].mean()))
    out = {}
    for name, mask in (('static_all', frame['static']),
                       ('static_unchanged', frame['static'] & ~frame['changed']),
                       ('static_changed', frame['static'] & frame['changed']),
                       *[(f'static_{c}', frame['static'] & (frame['category'] == c)) for c in ('creature', 'free', 'hud')],
                       ('moved_all', ~frame['static'])):
        out[name] = {'policy_mass_on_w': stat(mask, 'mass'), 'drive_at_w': stat(mask, 'drive'),
                     'log_odds_of_w': stat(mask, 'odds')}
    out['probes'] = len(rows)
    (OUT / 'eval').mkdir(parents=True, exist_ok=True)
    (OUT / 'eval' / f'habituation_{label}.json').write_text(json.dumps(out, indent=1) + '\n')
    print(label, json.dumps(out), flush=True)


# ---------------------------------------------------------------- CPU checks

def check():
    """CPU fp32: (1) the look path equals an explicit masked full-sequence attention with the look token appended;
    (2) the world's outputs don't change with the look token; (3) changing the glimpse inputs leaves the look's logits
    bit-equal; (4) the look loss's gradient reaches only the look module and the shared block weights; (5) the grouped
    streaming step equals the chunked denoiser with episode masks across an episode start."""
    torch.manual_seed(0)
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    model = M.M0(cfg)
    model.load_state_dict(saved['model'])
    model.denoiser.look = Look(model.denoiser.W)
    with torch.no_grad():                                                # a non-trivial head for the checks
        model.denoiser.look.head[2].weight.normal_(0, 0.02)
    den = model.denoiser.eval()
    den.phys = den.phys.cpu()
    B, n_frames, Kt = 2, 6, cfg['denoiser']['memory_tokens']
    g = torch.Generator().manual_seed(7)
    rnd = lambda *s: torch.randn(*s, generator=g)
    x_all = (rnd(B, n_frames, 81, 16).tanh(), rnd(B, n_frames, 9, 64).tanh(), rnd(B, n_frames, 8).tanh())
    mem_all = (rnd(B, n_frames, Kt, den.W), rnd(B, n_frames, 81, M.Record.size(cfg, coarse=True)))
    act = torch.randint(0, 17, (B, n_frames), generator=g)
    fix = torch.stack([C.CENTRES[torch.randint(49, (n_frames,), generator=g)] for _ in range(B)])
    k, tc = den.k_max, cfg['edm']['shortcut']['context_signal']
    code = torch.full((B, 1), M.shortcut_code(tc, k.bit_length() - 1, k))
    report = {}
    with torch.no_grad():
        cache = den.new_cache()
        for t in range(n_frames - 1):
            _, new = den.step(tuple(z[:, t:t + 1] for z in x_all), code, act[:, t:t + 1],
                              tuple(z[:, t:t + 1] for z in mem_all), fix[:, t:t + 1], cache)
            cache = den.commit(cache, new)
        t = n_frames - 1
        xt = tuple(z[:, t:t + 1] for z in x_all)
        mt = tuple(z[:, t:t + 1] for z in mem_all)
        kept = []
        out, new = den.step(xt, code, act[:, t:t + 1], mt, fix[:, t:t + 1], cache, kept)
        cond = den.conds(code, act[:, t:t + 1])[0]
        logits = look_logits(den, kept, cache['kv'], cond, cache['t'])
        # (1) explicit masked attention, block by block, with the look token in the sequence
        tok, ang = den.embed(xt, mt, fix[:, t:t + 1])
        n = tok.shape[2]
        xs = torch.cat([tok, den.look.base.expand(B, 1, 1, -1)], 2)          # [B, 1, n + 1, W]
        ang_s = torch.cat([ang, ang.new_zeros(B, 1, 1, ang.shape[-1])], 2)
        conds = den.conds(code, act[:, t:t + 1])
        phys = torch.zeros(n + 1, dtype=torch.bool)
        phys[den.phys] = True
        is_look = torch.zeros(n + 1, dtype=torch.bool)
        is_look[n] = True
        glimpse = ~phys & ~is_look
        i = 0
        for j, blk in enumerate(den.blocks):
            (sh1, sc1, g1, sh2, sc2, g2), mg = (blk.mod(F.silu(z)).unsqueeze(2).chunk(6, -1) for z in conds)
            sel = lambda a, b: torch.where(glimpse[None, None, :, None], b, a)
            h = sel(blk.n1(xs) * (1 + sc1) + sh1, blk.n1(xs) * (1 + mg[1]) + mg[0])
            if blk.temporal:
                at = torch.full((B, 1, n + 1, den.hd // 2), float(cache['t'])) * den.f_time
                q, kk, vv = blk.attn.project(h, at)                               # [B, 1, H, n + 1, hd]
                k0, v0 = cache['kv'][i]
                i += 1
                F_ = k0.shape[1]
                keys = torch.cat([k0.permute(0, 2, 1, 3, 4).flatten(2, 3), kk[:, 0]], -2)
                vals = torch.cat([v0.permute(0, 2, 1, 3, 4).flatten(2, 3), vv[:, 0]], -2)
                past_phys = phys[:n].repeat(F_)
                cols = torch.cat([past_phys, phys])                               # past frames' tokens, then this frame's
                allow = torch.zeros(n + 1, F_ * n + n + 1, dtype=torch.bool)
                allow[phys] = torch.cat([past_phys, phys & ~is_look])
                allow[glimpse] = torch.cat([torch.ones(F_ * n, dtype=torch.bool), ~is_look])
                allow[is_look] = torch.cat([past_phys, phys | is_look])
                del cols
            else:
                q, kk, vv = blk.attn.project(h, ang_s)
                keys, vals = kk[:, 0], vv[:, 0]
                allow = torch.zeros(n + 1, n + 1, dtype=torch.bool)
                allow[phys] = phys & ~is_look
                allow[glimpse] = ~is_look
                allow[is_look] = phys | is_look
            a = F.scaled_dot_product_attention(q[:, 0], keys, vals, attn_mask=allow)
            a = blk.attn.out(a.transpose(1, 2).flatten(-2))[:, None]
            xs = xs + sel(g1 * a, mg[2] * a)
            hh = sel(blk.n2(xs) * (1 + sc2) + sh2, blk.n2(xs) * (1 + mg[4]) + mg[3])
            xs = xs + sel(g2 * blk.mlp(hh), mg[5] * blk.mlp(hh))
        ref_logits = den.look.head(den.final_norm(xs)[:, 0, n]).float()
        ref_out = den.head(xs[:, :, :n], conds)
        report['look_vs_reference_max_abs'] = float((logits - ref_logits).abs().max())
        report['world_vs_reference_max_abs'] = max(float((a_ - b_).abs().max()) for a_, b_ in zip(out, ref_out))
        # (3) the glimpse can't reach the look
        kept2 = []
        den.step((xt[0], xt[1] * -1 + 0.3, xt[2]), code, act[:, t:t + 1], mt, fix[:, t:t + 1], cache, kept2)
        report['look_logits_glimpse_swap_bit_equal'] = bool(torch.equal(look_logits(den, kept2, cache['kv'], cond, cache['t']), logits))
        # (2) the world's outputs with a different look token
        before = [z.clone() for z in den.step(xt, code, act[:, t:t + 1], mt, fix[:, t:t + 1], cache)[0]]
        den.look.base.add_(1.0)
        after = den.step(xt, code, act[:, t:t + 1], mt, fix[:, t:t + 1], cache)[0]
        den.look.base.sub_(1.0)
        report['world_outputs_bit_equal_after_look_change'] = all(torch.equal(a_, b_) for a_, b_ in zip(before, after))
    # (4) gradient boundary
    model.zero_grad(set_to_none=True)
    lg = look_logits(den, kept, cache['kv'], cond.detach(), cache['t'])
    executed(lg).log()[:, 3].sum().backward()
    touched = sorted({nm.split('.')[0] + '.' + nm.split('.')[1] for nm, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0})
    report['gradient_reaches'] = touched
    report['gradient_outside_blocks_and_look'] = [nm for nm, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0
                                                  and not (nm.startswith('denoiser.blocks.') or nm.startswith('denoiser.look.')
                                                           or nm.startswith('denoiser.final_norm'))]
    model.zero_grad(set_to_none=True)
    # (5) per-episode grouping = each stream streamed alone (its cache restarted at its episode start), and
    # (6) the fast world step (Codex) = the native one: physical keys / values, look logits and look gradients
    episode = torch.tensor([[1] * n_frames, [1, 1, 1, 2, 2, 2]])
    first = (episode != torch.cat([episode[:, :1] * 0, episode[:, :-1]], 1)).numpy()
    codes = torch.full((B, n_frames), code[0, 0].item())

    def stream(fast, rows=None, grad=False):
        FAST['world'] = fast
        rows = list(range(B)) if rows is None else rows
        cache, counts, out = den.new_cache(), np.zeros(len(rows), int), []
        for t in range(n_frames):
            counts[first[rows, t]] = 0
            if len(rows) == 1 and first[rows[0], t]:
                cache = den.new_cache() | {'t': cache['t']}
            pick = lambda z: z[rows][:, t:t + 1]
            new, lg = grouped_step(den, tuple(pick(z) for z in x_all), codes[rows][:, t:t + 1], pick(act),
                                   tuple(pick(z) for z in mem_all), pick(fix), cache, counts, look_t=cache['t'], grad=grad)
            phys_kv = [z.index_select(-2, den.phys) for kv in new for z in kv]
            out.append((lg, phys_kv))
            cache = den.commit(cache, new)
            counts = np.minimum(counts + 1, den.window)
        FAST['world'] = False
        return out
    with torch.no_grad():
        both = stream(False)
        alone = [stream(False, [b_]) for b_ in range(B)]
        report['grouped_vs_alone_logits_max_abs'] = max(float((both[t][0][b_] - alone[b_][t][0][0]).abs().max())
                                                        for t in range(n_frames) for b_ in range(B))
        fast = stream(True)
        report['fast_world_logits_bit_equal'] = all(torch.equal(a_[0], b_[0]) for a_, b_ in zip(fast, both))
        report['fast_world_physical_kv_bit_equal'] = all(torch.equal(u, v) for a_, b_ in zip(fast, both) for u, v in zip(a_[1], b_[1]))
    grads = {}
    for fast_ in (False, True):
        model.zero_grad(set_to_none=True)
        out = stream(fast_, grad=True)
        sum(executed(lg).log()[:, 5].sum() for lg, _ in out).backward()
        grads[fast_] = torch.cat([q.grad.flatten() for q in model.parameters() if q.grad is not None])
    report['fast_world_look_gradient_bit_equal'] = bool(torch.equal(grads[False], grads[True]))
    model.zero_grad(set_to_none=True)
    print(json.dumps(report, indent=1), flush=True)
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / 'check.json').write_text(json.dumps(report, indent=1) + '\n')
    assert report['look_vs_reference_max_abs'] < 1e-4 and report['world_vs_reference_max_abs'] < 1e-4
    assert report['look_logits_glimpse_swap_bit_equal'] and report['world_outputs_bit_equal_after_look_change']
    assert not report['gradient_outside_blocks_and_look']
    assert report['grouped_vs_alone_logits_max_abs'] < 1e-4
    assert report['fast_world_logits_bit_equal'] and report['fast_world_physical_kv_bit_equal']
    assert report['fast_world_look_gradient_bit_equal']


if __name__ == '__main__':
    if ARGS[0] == 'check':
        check()
    elif ARGS[0] == 'train':
        train(ARGS[1], int(ARGS[2]), smoke='smoke' in ARGS)
    elif ARGS[0] == 'monitor':
        monitor(ARGS[1] if ARGS[1] == 'start' else Path(ARGS[1]), 'smoke_' * ('smoke' in ARGS) + ARGS[2], smoke='smoke' in ARGS)
    elif ARGS[0] == 'readout':
        readout(ARGS[1] if ARGS[1] == 'start' else Path(ARGS[1]), 'smoke_' * ('smoke' in ARGS) + ARGS[2], smoke='smoke' in ARGS)
    elif ARGS[0] == 'habituation':
        habituation(ARGS[1] if ARGS[1] == 'start' else Path(ARGS[1]), 'smoke_' * ('smoke' in ARGS) + ARGS[2], smoke='smoke' in ARGS)
    elif ARGS[0] == 'preflight':
        preflight()
    else:
        raise SystemExit(__doc__)
