"""Held-out chunk loss, causal/streaming invariance, and normal sampler panel for the pilot."""
import argparse
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch

import pilot as P
from pilot import DEV, D, FR, M, PA, PL, PR, S2, TR, W

ROOT = Path(__file__).resolve().parent / "run"
PROJECT_LAYERS = (4, 8)


def parts_from_dev(episodes):
    with np.load(W.S.LABELS / 's0_dev_labels.npz') as a:
        starts = np.r_[0, np.cumsum(a['ep_T'] + 1)]
        keys = {(int(sh), int(sl)): i for i, (sh, sl) in enumerate(zip(a['ep_shard'], a['ep_slot']))}
        rows = [keys[(e.shard, e.slot)] for e in episodes]
        assert all(int(a['ep_T'][row]) == e.T for row, e in zip(rows, episodes))
        return a['s_pos'].astype(np.int64), starts[rows]


def configure_eval(arm, path):
    native_load = W.load_world
    def load_world(update):
        native = W.load_world
        W.load_world = native_load
        try:
            model, cfg, parts = P.load(arm, path)
            if arm == 'store':
                for i, block in enumerate(model.denoiser.blocks, 1):
                    if block.temporal:
                        block.store_enabled = i in PROJECT_LAYERS
            return model, cfg, parts
        finally:
            W.load_world = native
    W.load_world = load_world
    return native_load


def available(mem, side):
    fixed = P.candidates(mem)

    @torch.no_grad()
    def fetch(score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
        p = fixed(score, b, t, xq, belief, k, explore, gen, unc_now)
        cov, _ = PA.SD.cover_of(mem, b, t, xq, max(int(t.max()), 1))
        shown = (cov.gather(1, p['frames'][..., None].expand(-1, -1, cov.shape[-1])) & p['fok'][..., None]).any(1)
        kind, age = PA.SD.kinds_of(cov, t)
        for i, (lane, step) in enumerate(zip(b.tolist(), t.tolist())):
            side[(lane, step)] = torch.stack([kind[i] == 0, (kind[i] == 1) & (age[i] <= 8),
                (kind[i] == 1) & (age[i] > 8) & shown[i], kind[i] == 2]).cpu()
        return p
    return fetch


@torch.no_grad()
def store_commit(den, x, action, memory, fix, cache, cfg, gen=None, paired=True):
    """A derived recent view. Store projections from this observation without a context denoising pass."""
    if paired:
        # Match the native sampler's RNG consumption for paired comparisons.
        for v in x:
            torch.randn(v.shape, device=v.device, generator=gen)
    src = M.Denoiser.embed(den, P.payload(x), memory, fix)[0]
    code = torch.full_like(action, M.shortcut_code(den.context_signal, den.k_max.bit_length()-1, den.k_max))
    conds = den.conds((code, code), action)
    ang = (float(cache['t']) * den.f_time).expand(len(src), 1, -1)
    new = [P.project_entry(block, adapter, src, conds, ang)
           for block, adapter in zip((b for b in den.blocks if b.temporal), den.store_adapters)]
    return den.commit(cache, new)


@torch.autocast("cuda", enabled=False)
def verify_mask_and_stream(den, x0, zt, code, pa, mem, fix, ep, valid, pin, mot, cfg):
    """Changing current/future observation payload must not affect the prediction at a tested earlier frame."""
    rows = ((ep == ep[:, -1:]) & valid).all(1).nonzero().flatten()[:1]
    if len(rows) == 0:
        return None
    sel = lambda x: x[rows]
    seq = lambda x: tuple(sel(y).float() for y in x)
    x0, zt = seq(x0), seq(zt)
    mem = seq(mem) if isinstance(mem, tuple) else sel(mem).float()
    pa, fix, ep, valid, mot = (sel(y) for y in (pa, fix, ep, valid, mot))
    code = tuple(sel(z) for z in code)
    pin = {k: sel(v) for k, v in pin.items()}
    den.place_input, den.motion_input = pin, mot
    den.stored_recent = P.payload(x0)
    base = den(zt, code, pa, mem, fix, ep, valid)
    cut = x0[0].shape[1] - 2
    bad = list(v.clone() for v in x0)
    bad[0][:, cut:] += 2
    den.stored_recent = P.payload(bad)
    future = den(zt, code, pa, mem, fix, ep, valid)
    bad = list(v.clone() for v in x0)
    bad[0][:, cut-1] += 2
    den.stored_recent = P.payload(bad)
    past = den(zt, code, pa, mem, fix, ep, valid)
    future_diff = max(float((a[:, :cut+1]-b[:, :cut+1]).abs().max()) for a,b in zip(base,future))
    past_diff = max(float((a[:, cut]-b[:, cut]).abs().max()) for a,b in zip(base,past))
    assert future_diff <= 1e-6 and past_diff > 1e-5, (future_diff, past_diff)
    cache = den.new_cache()
    stream_err = []
    den.stored_recent = None
    for i in range(x0[0].shape[1]):
        t = lambda q: q[:, i:i+1]
        den.place_input, den.motion_input = {k:t(v) for k,v in pin.items()}, t(mot)
        m = tuple(t(v) for v in mem) if isinstance(mem, tuple) else t(mem)
        o, _ = den.step(tuple(t(v) for v in zt), tuple(t(v) for v in code), t(pa), m, t(fix), cache)
        stream_err.append(max(float((a-t(b)).abs().max()) for a,b in zip(o,base)))
        cache = store_commit(den, tuple(t(v) for v in x0), t(pa), m, t(fix), cache, cfg, paired=False)
    # Single-stream inference kernel timing with a four-entry context and a realistic payload. No paired noise in
    # the new write; paired noise is only needed to match outcomes in the actual evaluation.
    base_t = lambda v: v[:, -1:]
    px = tuple(base_t(v) for v in x0)
    pm = tuple(base_t(v) for v in mem) if isinstance(mem, tuple) else base_t(mem)
    den.place_input, den.motion_input = {k:base_t(v) for k,v in pin.items()}, base_t(mot)
    pa_ = base_t(pa); fx_ = base_t(fix)
    rng = torch.Generator(device=DEV).manual_seed(2134)
    def timing(fn):
        with TR.autocast(DEV, cfg):
            c = cache
            for _ in range(4):
                c = fn(c)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(25):
                c = fn(c)
            torch.cuda.synchronize()
        return (time.perf_counter()-t0) * 1000 / 25
    native_ms = timing(lambda c: M.context_pass(den, px, pa_, pm, fx_, c, cfg, rng))
    projected_ms = timing(lambda c: store_commit(den, px, pa_, pm, fx_, c, cfg, rng, paired=False))
    den.place_input, den.motion_input = pin, mot
    result = {'future_or_current_payload_max_change': future_diff, 'prior_payload_max_change': past_diff,
              'chunk_to_stream_max_abs': max(stream_err), 'native_context_commit_ms': native_ms,
              'projected_context_commit_ms': projected_ms}

    assert result['chunk_to_stream_max_abs'] < 2e-4, result
    return result


def audit(arm, path, label):
    configure_eval(arm, path)
    ns = vars(PA).copy()
    ns.update(parts_from_dev=parts_from_dev, available=available, verify_mask_and_stream=verify_mask_and_stream,
              arm=arm, CHECK={}, CHUNKS=6, WARM=2,
              KINDS=('previous', 'recent_revisit', 'archive_revisit', 'new', 'hud', 'glimpse', 'lighting'))
    ns["both_layers"] = PROJECT_LAYERS == (4, 8)
    main = inspect.getsource(PA.main)
    a = main.index('    streams = PR.PosStreams')
    b = main.index('    side = {}', a)
    main = main[:a] + '''    sel = [e for e in split['dev'] if e.T >= 256]
    sel = [sel[i] for i in np.random.default_rng(66211).choice(len(sel), size=48, replace=False)]
    streams = PR.PosStreams(sel, d['streams'], P, seed=66211, targets_offsets=D.frame_offsets(sel))
    spos, start = parts_from_dev(sel)
    carry = model.belief.initial(d['streams'], DEV)
    cache = torch.zeros_like(ck['cache'], device=DEV)
    record = model.record.zero(d['streams'], DEV)
    sb = FR.ChunkMemory(parts, d['streams'], sel, spos, start, Bd)
    sb.K = 4
    sb.cache = FR.empty_pin((d['streams'], 16), 4, nW, Bd)
''' + main[b:]
    main = main.replace('pool_fetch(sb.mem, side)', 'available(sb.mem, side)').replace('den.mem_score, gen, k=16, explore=0)', 'den.mem_score, gen, k=4, explore=0)')
    a = main.index('        den.place_input = pin', main.index('    def forward('))
    b = main.index('\n    def context(', a)
    main = main[:a] + '''        from pilot import payload, clear_sources
        den.place_input = pin
        den.motion_input = mot
        code = (code, code)
        if arm == 'store':
            if both_layers and not CHECK:
                found = verify_mask_and_stream(den, xw, zn, code, pa, mem_, fx, ep, va, pin, mot, cfg)
                if found is not None:
                    CHECK.update(found)
                    print('causal and streaming checks:', CHECK, flush=True)
            den.place_input, den.motion_input = pin, mot
            clear_sources(den)
            den.stored_recent = payload(xw)
        with TR.autocast(DEV, cfg):
            out = den(zn, code, pa, mem_, fx, ep, va)
        if arm == 'store':
            den.stored_recent = None
            clear_sources(den)
        errs = tuple((o[:, -1].float() - z[:, -1].float()).square() for o,z in zip(out,xw))
        return errs[0].sum(-1), errs[1].sum((1,2)), errs[2].sum(-1)
''' + main[b:]
    a = main.index('        moved = (mot.abs()')
    b = main.index('        for s in LEVELS:', a)
    main = main[:a] + '''        masks = dict(zip(KINDS[:4], kinds.unbind(1)))
        res = {'n': n, 'episode': AUD['epids'][b_.cpu().numpy(), t_.cpu().numpy()],
               'target_time': AUD['ts'][b_.cpu().numpy(), t_.cpu().numpy()],
               'counts': {kn: m.sum(-1).numpy() for kn,m in masks.items()}}
''' + main[b:]
    a = main.index('            errs = {}', a)
    b = main.index('        rows_out.append(res)', a)
    main = main[:a] + '''            with torch.no_grad():
                p, g, v = (a.cpu() for a in forward(xw, noise, s, q, aux))
            e = {kn: (p[:, cells.cpu()] * m).sum(-1).numpy() for kn,m in masks.items()}
            res[s] = {'err': dict(e, hud=p[:, MAP:].sum(-1).numpy(), glimpse=g.numpy(), lighting=v.numpy(),
                                   full=(p.sum(-1)+g+v).numpy()), 'ramp': ramp[s]}
''' + main[b:]

    def save(rows, world):
        out = {}
        for k in ('episode','target_time'):
            out[k] = np.concatenate([r[k] for r in rows])
        for k in ns['KINDS'][:4]:
            out[f'count_{k}'] = np.concatenate([r['counts'][k] for r in rows])
        for k in (*ns['KINDS'], 'full'):
            out[k] = np.concatenate([sum(r[s]['err'][k]*r[s]['ramp'] for s in PA.LEVELS) for r in rows])
            out[f's0_{k}'] = np.concatenate([r[0]['err'][k] for r in rows])
        np.savez(ROOT/f'{label}.npz', **out)
        print('saved', label, len(out['episode']), len(np.unique(out['episode'])), flush=True)
        if CHECK := ns['CHECK']:
            (ROOT/f'{label}_checks.json').write_text(json.dumps(CHECK, indent=2)+'\n')
        if arm == 'store' and PROJECT_LAYERS == (4, 8):
            assert CHECK

    ns['summarise'] = save
    exec(compile(main, PA.__file__, 'exec'), ns)
    ns['main']('split')


def panel(arm, path, label):
    load = configure_eval(arm, path)
    loader = W.load_world
    def wrapped_load(update):
        model, cfg, parts = loader(update)
        W.RUN = ROOT / label
        W.RUN.mkdir(exist_ok=True)
        return model, cfg, parts
    W.load_world = wrapped_load
    native_panel = W.LM.panel
    src = inspect.getsource(native_panel)
    scope = vars(W.LM).copy()
    scope.update(PILOT_EPISODES=16, PILOT_STARTS=12)
    exec(src.replace('[:8 if smoke else 120]', '[:PILOT_EPISODES]').replace('6 if smoke else 40', 'PILOT_STARTS'), scope)
    W.LM.panel = scope['panel']
    FR.FrameMemory.fetch = lambda self, *args, **kwargs: P.candidates(self)(*args, **kwargs)
    if arm == 'store':
        M.context_pass = store_commit
    W.reading1(2000)


def dream(arm, path, label):
    configure_eval("native" if arm == "shared_native" else arm, path)
    loader = W.load_world
    def load(update):
        model, cfg, parts = loader(update)
        W.RUN = ROOT / label
        W.RUN.mkdir(exist_ok=True)
        return model, cfg, parts
    W.load_world = load
    panel_source = inspect.getsource(W.LM.panel)
    panel_scope = vars(W.LM).copy()
    exec(panel_source.replace('[:8 if smoke else 120]', '[:16]').replace('6 if smoke else 40', '12'), panel_scope)
    W.LM.panel = panel_scope['panel']
    FR.FrameMemory.fetch = lambda self, *args, **kwargs: P.candidates(self)(*args, **kwargs)
    src = inspect.getsource(W.reading4)
    src = src.replace('smp = parts["motion"].sample(last_p[sl["memory"]], last_v[sl["memory"]], pa[sl["memory"]], gm)',
                      'smp = rec_m[None].expand(MF, -1)')
    src = src.replace('    eps_all = sorted({k[2] for k in acc})',
                       '    res["by_episode"] = [[*k,*v] for k,v in sorted(acc.items())]\n    eps_all = sorted({k[2] for k in acc})')
    scope = vars(W)
    if arm == 'store':
        M.context_pass = store_commit
    if arm in ('store', 'shared_native'):
        # Both archival lookup and the recent raw source come from the same observation entry in the dream store.
        decl = '                dm = DreamMemory(parts, mem_c, b, cc[b]["snap"][t], t, H, Bn)'
        assert src.count(decl) == 1
        src = src.replace(decl+'\n', '').replace('                cache = den.new_cache()', decl+'\n                cache = den.new_cache()')
        src = src.replace('tuple(rep(at(k, dt)).float()[:, None] for k in ("p", "g", "v"))', 'entry(dm, t + dt)')
        src = src.replace('                        dm.write_dream(pose, out[0], out[2], out[1], fixj)\n', '')
        src = src.replace('                        cache = M.context_pass(den, tuple(x[:, None] for x in out),',
                          '                        dm.write_dream(pose, out[0], out[2], out[1], fixj)\n                        cache = M.context_pass(den, entry(dm, t+j),')
        def entry(dm, t):
            return dm.tok[:, t:t+1].float(), dm.g[:, t:t+1].float(), dm.light[:, t:t+1].float()
        scope['entry'] = entry
        # The four-frame projection is a derived view owned by the observation store's dream branch.
        # The sampler receives that view, never a second independently written observation history.
        src = src.replace('cache = den.new_cache()', 'dm.recent_view = den.new_cache()')
        src = src.replace('cache = M.context_pass', 'dm.recent_view = M.context_pass')
        src = src.replace(', cache, cfg, g)', ', dm.recent_view, cfg, g)')
    exec(compile(src, W.__file__, 'exec'), scope)
    W.reading4(2000, smoke=True, H=16, MF=2)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['audit','panel','dream'])
    ap.add_argument('arm', choices=['native','store','shared_native'])
    ap.add_argument('label')
    ap.add_argument('--weights', type=Path)
    ap.add_argument('--project-layers', default='4,8', choices=['4', '8', '4,8'])
    args = ap.parse_args()
    PROJECT_LAYERS = tuple(map(int, args.project_layers.split(',')))
    if args.mode != 'audit' and PROJECT_LAYERS != (4, 8):
        ap.error('layer substitutions are frozen chunk diagnostics only')
    globals()[args.mode](args.arm, args.weights, args.label)
