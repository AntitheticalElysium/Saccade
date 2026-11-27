"""Bounded checkpoint study. Source temporal K/V from the stored percept instead of the hidden-frame cache."""
import argparse
import importlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PA = importlib.import_module('artifacts.experiments.20261127_gumbel_fetch.pool_audit')
W, FR, PL, PR, S2, D, M, TR = PA.W, PA.FR, PA.PL, PA.PR, PA.S2, PA.D, PA.M, PA.TR
DEV, SB = W.DEV, W.SB
ROOT = Path(__file__).resolve().parent / "run"
BASE = PA.CA.SPLIT / 'denoiser_2000.pt'


def project_entry(block, adapter, source, source_conds, angles):
    # Reuse the original temporal projections, learned time phases and adaptive normalization.
    n, g = M.N, M.G
    prim, fine = [block.mod(F.silu(v)).unsqueeze(2).chunk(6, -1) for v in source_conds]
    hx = block.n1(source)
    parts = (hx[:, :, :n], hx[:, :, n:n+g], hx[:, :, n+g:])
    hx = torch.cat([t * (1 + m[1]) + m[0] for t, m in zip(parts, (prim, fine, prim))], dim=2)
    hx = hx + adapter(hx)
    _, keys, values = block.attn.project(hx, angles[:, :, None].expand(-1, -1, hx.shape[2], -1))
    return keys, values


def bind_reads(den):
    """Use the same chronological mask and temporal attention, with stored encoder outputs as prior K/V source.

    The query's own slot remains the normal hidden state. The stored source sees nothing from the current query.
    Each row's stored payload is a context observation only for rows at a strictly later time in the same episode.
    """
    if hasattr(den, 'store_adapters'):
        return
    blocks = [b for b in den.blocks if b.temporal]
    adapters = [nn.Sequential(nn.Linear(den.W, 32), nn.GELU(), nn.Linear(32, den.W)) for b in blocks]
    den.store_adapters = nn.ModuleList(adapters).to(DEV)
    for a in den.store_adapters:
        nn.init.zeros_(a[-1].weight)
        nn.init.zeros_(a[-1].bias)
    den.use_stored_recent = True
    den.stored_recent = den.stored_recent_sub = None
    den.source_embed = den.source_cond = None
    base_forward = den.forward
    base_loss = M.shortcut_loss

    def source_forward(x, code, prev_action, memory, fix, episode, valid):
        if not den.use_stored_recent or den.stored_recent is None:
            return base_forward(x, code, prev_action, memory, fix, episode, valid)
        source = den.stored_recent if len(x[0]) == len(den.stored_recent[0]) else den.stored_recent_sub
        assert source is not None and source[0].shape[:2] == x[0].shape[:2]
        with torch.no_grad():
            den.source_embed = M.Denoiser.embed(den, source, memory, fix)[0]
            clean_code = torch.full_like(code[0], M.shortcut_code(den.context_signal, den.k_max.bit_length()-1, den.k_max))
            den.source_cond = den.conds((clean_code, clean_code), prev_action)
        try:
            return base_forward(x, code, prev_action, memory, fix, episode, valid)
        finally:
            den.source_cond = den.source_embed = None

    def source_loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None):
        if d is not den:
            return base_loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
        den.context_signal = sc['context_signal']
        den.stored_recent = payload(x0)
        den.stored_recent_sub = tuple(v[bootstrap] for v in den.stored_recent)
        try:
            return base_loss(d, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise)
        finally:
            den.stored_recent = den.stored_recent_sub = None

    def use_source(block, adapter):
        forward = block.forward
        # Pass the store features into the closure captured by checkpoint recomputation. The wrapper on
        # Denoiser.forward alone would otherwise clear them before backward.
        def run(h, c, ang, mask=None, cache=None, phys=None, pkv=None, ctx=None):
            source = block._stored_source
            source_conds = block._stored_cond
            if mask is None or source is None or not block.store_enabled:
                return forward(h, c, ang, mask, cache, phys, pkv, ctx)
            assert ctx is None
            keys, values = project_entry(block, adapter, source, source_conds, ang)
            return forward(h, c, ang, mask, cache, phys, pkv, (keys, values))
        block._stored_source = block._stored_cond = None
        block.store_enabled = True
        block.forward = run

    for block, adapter in zip(blocks, den.store_adapters):
        use_source(block, adapter)

    def put_source(_mod, _args):
        if den.use_stored_recent and den.source_embed is not None:
            for block in blocks:
                block._stored_source = den.source_embed
                block._stored_cond = den.source_cond

    # Denoiser.embed is the first call in forward. It also materializes the historical reader as before.
    native_embed = den.embed
    def embed(x, memory, fix):
        put_source(None, None)
        return native_embed(x, memory, fix)
    den.embed = embed
    den.forward = source_forward
    M.shortcut_loss = source_loss


def payload(x0):
    """Same payload and precision as the frame entries in PlaceMemory.write."""
    return x0[0].half().float(), x0[1].half().float(), x0[2].float()


def clear_sources(den):
    for b in den.blocks:
        if b.temporal:
            b._stored_source = b._stored_cond = None


def load(arm, path=None):
    W.RUN = PA.CA.SPLIT
    model, cfg, parts = W.load_world(2000)
    den = model.denoiser
    if arm == 'store':
        bind_reads(den)
        den.context_signal = cfg['edm']['shortcut']['context_signal']
    if path is not None:
        state = torch.load(path, map_location=DEV, weights_only=False)
        den.load_state_dict(state['read'])
    return model, cfg, parts


def candidates(mem):
    """A fixed supply of four historical observations. Same policy in every arm, no learned reranking."""
    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        fm = max(int(t.max()), 1)
        facts, valid, mc = mem.facts(b, t, xq, fm, unc_now, memcell=True)
        eligible = valid & (torch.arange(fm, device=DEV)[None] < t[:, None] - 4)
        ranked = facts[..., 0].float().masked_fill(~eligible, -torch.inf).flip(-1).argsort(dim=-1, descending=True, stable=True)
        ids = fm - 1 - ranked[:, :min(k, fm)]
        ok = eligible.gather(1, ids)
        if fm < k:
            ids, ok = F.pad(ids, (0, k-fm)), F.pad(ok, (0, k-fm))
        f = facts.gather(1, ids[..., None].expand(-1, -1, FR.NF)) * ok[..., None]
        c, loc, kok = mem.content(b, ids, ok)
        return {'content': c.half(), 'fth': loc.float(), 'facts': f, 'kok': kok,
                'xq': xq.float(), 'belief': belief.half(), 'frames': ids, 'fok': ok, 'memcell': mc}
    return fetch


def train(arm, updates, cap):
    torch.manual_seed(61127)
    torch.cuda.manual_seed_all(61127)
    ROOT.mkdir(exist_ok=True)
    t0 = time.monotonic()
    model, cfg, parts = load(arm)
    den = model.denoiser
    ck = torch.load(S2.P15, map_location=DEV, weights_only=False)
    d, p = cfg['data'], cfg['data']['context_prefix']
    # Finetune the existing denoiser conservatively. The frame scorer and place estimator stay fixed.
    weights, adapters = [], []
    for name, prm in den.named_parameters():
        if name.startswith('mem_score.'):
            continue
        prm.requires_grad_(True)
        (adapters if name.startswith('store_adapters.') else weights).append(prm)
    opt = torch.optim.AdamW([{'params': weights, 'lr': 1e-5}, {'params': adapters, 'lr': 1e-4}],
                            betas=tuple(cfg['optimizer']['betas']), eps=cfg['optimizer']['eps'], weight_decay=.01)
    # The resume snapshot preceding the installed reader is only a stream/conditioning source.
    split = D.load_split(cfg)['train']
    streams = PR.PosStreams(split, d['streams'], p, seed=ck['world_seed'], targets_offsets=D.frame_offsets(split))
    streams.load_state(ck['streams'])
    sp, starts = PR.label_positions(split)
    carry, cache, record = ck['carry'], ck['cache'].to(DEV), ck['record'].to(DEV)
    base, world_seed = ck['state']['update'], ck['world_seed']
    del ck
    sb = FR.ChunkMemory(parts, d['streams'], split, sp, starts, W.belief_dim(cfg))
    sb.K = 4
    sb.cache = FR.empty_pin((d['streams'], 16), 4, FR.relations(parts)['nW'], sb.Bd)
    sb.mem.fetch = candidates(sb.mem)
    model.gaze_forecast = None
    model.train()
    # Source tensors belong to the individual denoiser invocation. Do not reuse checkpoint closures across
    # shortcut bootstraps; use ordinary autograd on smaller microbatches for this pilot.
    den.checkpoint = False
    rows_ = list(np.array_split(np.arange(d['streams']), d['streams']))
    gen = torch.Generator(device=DEV)
    stats = []
    for u in range(1, updates + 1):
        if time.monotonic() - t0 > cap:
            break
        chunk = streams.next(64)
        with torch.no_grad(), TR.autocast(DEV, cfg):
            percept = model.perception(torch.as_tensor(chunk['frames'], device=DEV), torch.as_tensor(chunk['fixation'], device=DEV))
        bel = W.beliefs(model, chunk, carry, cache, record, cfg, np.array_split(np.arange(d['streams']), W.BELIEF_GROUPS), percept)
        gen.manual_seed(SB['explore_seed'] + base + u)
        pin, motion = sb.feats(chunk, percept, bel, den.mem_score, gen, k=4, explore=0)
        del percept, bel
        opt.zero_grad(set_to_none=True)
        boot = TR.bootstrap_rows(cfg, world_seed, base + u)
        losses = []
        for rows in rows_:
            den.place_input = W.select(pin, torch.as_tensor(rows, device=DEV))
            den.motion_input = motion[rows]
            clear_sources(den)
            terms, c_new, cache_new, rec_new = TR.p1_losses(model, D.select(chunk, rows), M.carry_rows(carry, rows), cache[rows],
                                                            None, cfg, boot[rows], base + u, None, record[rows], None)
            (terms['g1'] / len(rows_)).backward()
            M.carry_put(carry, rows, c_new)
            cache[rows], record[rows] = cache_new, rec_new
            losses.append(terms['g1'].detach())
        norm = torch.nn.utils.clip_grad_norm_(weights + adapters, 1.0, error_if_nonfinite=True)
        opt.step()
        clear_sources(den)
        den.place_input = den.place_sub = None
        stats.append({'step': u, 'g1': float(torch.stack(losses).mean()), 'norm': float(norm), 'seconds': time.monotonic() - t0})
        if u == 1 or u % 10 == 0 or u == updates:
            print(json.dumps(stats[-1]), flush=True)
            if arm == 'store':
                print('adapter grad', [float(a[-1].weight.grad.norm()) for a in den.store_adapters],
                      'peak GiB', torch.cuda.max_memory_allocated() / 2**30, flush=True)
            (ROOT / f'{arm}_{updates}_train.json').write_text(json.dumps(stats, indent=2)+'\n')
        if u in {1, 20, 60, 120, updates}:
            torch.save({'read': den.state_dict(), 'step': u}, ROOT / f'{arm}_{updates}_{u}.pt')
    if stats and stats[-1]['step'] != updates:
        torch.save({'read': den.state_dict(), 'step': stats[-1]['step']}, ROOT / f'{arm}_{updates}_cap.pt')
        (ROOT / f'{arm}_{updates}_train.json').write_text(json.dumps(stats, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=['store'])
    parser.add_argument('--updates', type=int, default=120)
    parser.add_argument('--cap', type=int, default=480)
    args = parser.parse_args()
    train(args.arm, args.updates, args.cap)
