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

def blurred(frames, acuity):
    """Each 7 x 7 cell pooled to the periphery's acuity (rounded, as Perception does) and upsampled back (nearest):
    20261123_gaze_decision_value.decision_value.blurred, which the information drive was measured with."""
    lead = frames.shape[:-3]
    f = frames.reshape(-1, 9, 7, 9, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7).float()
    f = F.interpolate(torch.round(F.adaptive_avg_pool2d(f, acuity)), size=(7, 7), mode='nearest')
    f = f.reshape(-1, 9, 9, 3, 7, 7).permute(0, 1, 4, 2, 5, 3).reshape(-1, 63, 63, 3)
    return f.round().clamp(0, 255).to(torch.uint8).reshape(*lead, 63, 63, 3)


def doubled(carry):
    return tuple(type(c)(*(torch.cat([getattr(c, f.name)] * 2) for f in dataclasses.fields(c))) for c in carry)


def halved(carry, n):
    return tuple(type(c)(*(getattr(c, f.name)[:n] for f in dataclasses.fields(c))) for c in carry)


def grouped_step(den, x, code, prev_action, memory, fix, cache, counts, look_t=None, grad=False):
    """Denoiser.step for one frame per stream, each stream reading only its own episode's committed frames: the newest
    counts[b] of the cache (the chunked form's episode mask, as s1.one_step groups by context length). With look_t,
    also the look token's logits (with gradient when `grad`). Returns (head outputs, this frame's keys / values, logits)."""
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
        kept = []
        with torch.no_grad():
            cond = den.conds(pick(code), pick(prev_action))[0]          # read as the world's keys / values: detached
            out, new = den.step(tuple(pick(z) for z in x), pick(code), pick(prev_action),
                                tuple(pick(z) for z in memory), pick(fix), sub, kept)
        logits = None
        if look_t is not None:
            with torch.set_grad_enabled(grad):
                logits = look_logits(den, kept, sub['kv'], cond, look_t)
        results.append((r, out, new, logits))
    if len(results) == 1:
        return results[0][1:]
    B = len(counts)
    full = lambda zs: torch.zeros((B, *zs[0].shape[1:]), dtype=zs[0].dtype, device=zs[0].device)

    def merge(parts):
        y = full(parts)
        for (r, *_), p in zip(results, parts):
            y[r] = p
        return y
    out = tuple(merge([res[1][i] for res in results]) for i in range(3))
    new = [tuple(merge([res[2][layer][i] for res in results]) for i in range(2)) for layer in range(len(results[0][2]))]
    logits = None
    if look_t is not None:                                               # index_put keeps each group's graph
        logits = torch.cat([res[3] for res in results])[torch.argsort(torch.cat([res[0] for res in results]))]
    return out, new, logits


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


def look_pass(model, cfg, chunk, carry, cache_b, record, seed, prefix, learn, profile=False):
    """Choose each new frame's window with the eye, frame by frame (the belief carries the previous glimpse), from the
    carried state at the chunk's start (Mamba carry, predicted beliefs of the prefix frames and of frame `prefix`, the
    record's state before frame 0). Writes chunk['fixation'][:, prefix:]. Returns the drive rewards [B, T], the
    executed policy's log-probabilities of the chosen windows [B, T] (with gradient when `learn`), the policies
    [B, T, 49], the choices [B, T] and the periphery / lighting [B, L, ...] of every frame."""
    den, clock = model.denoiser, Clock(profile)
    clock()
    c = TR.tensors(chunk, DEV)
    first, valid = c['first'], c['valid']
    B, L = first.shape
    k, tc = den.k_max, cfg['edm']['shortcut']['context_signal']
    tau = tc / k
    code = torch.full((B, 1), M.shortcut_code(tc, k.bit_length() - 1, k), device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(int(seed) * 1_000_003 + CFG['look']['context_seed'])
    draw = torch.Generator(device=DEV).manual_seed(int(seed) * 1_000_003 + CFG['look']['gaze_seed'])
    first_np, valid_np = np.asarray(chunk['first']), np.asarray(chunk['valid'])
    centres = C.CENTRES.to(DEV)
    assert model.record is not None and not model.record.fovea, 'P1.5: the record reads only the periphery'
    with torch.no_grad(), TR.autocast(DEV, cfg):
        Pall = model.perception(c['frames'], c['fixation'])               # periphery and lighting don't depend on the window
        rin, rst = model.record.scan(model.record.input(Pall.p), first, record)
        blur = blurred(c['frames'][:, prefix:], model.perception.acuity)
    clock('perceive_record')
    noisy = lambda z: (1 - tau) * torch.randn(z.shape, device=DEV, generator=gen) + tau * z
    zeros_g = torch.zeros_like(Pall.g[:, :1])
    dcache, counts = den.new_cache(), np.zeros(B, int)
    window = den.window
    with torch.no_grad(), TR.autocast(DEV, cfg):                        # the prefix enters the context as it was seen
        for t in range(prefix):
            counts[first_np[:, t] | ~valid_np[:, t]] = 0
            bp = cache_b[:, t] * (~first[:, t])[:, None]
            x = tuple(noisy(z[:, t:t + 1]) for z in Pall.parts())
            _, new, _ = grouped_step(den, x, code, c['prev_action'][:, t:t + 1],
                                     (model.belief.memory(bp[:, None]), rin[:, t:t + 1]), c['fixation'][:, t:t + 1],
                                     dcache, counts)
            dcache = den.commit(dcache, new)
            counts = np.where(valid_np[:, t], np.minimum(counts + 1, window), 0)
    clock('prefix_context')
    rewards, logps, policies, choices = [], [], [], []
    bp = cache_b[:, prefix]
    for t in range(prefix, L):
        counts[first_np[:, t] | ~valid_np[:, t]] = 0
        with TR.autocast(DEV, cfg):
            with torch.no_grad():
                bpt = bp * (~first[:, t])[:, None]
                memory = (model.belief.memory(bpt[:, None]), rin[:, t:t + 1])
                x = (noisy(Pall.p[:, t:t + 1]), zeros_g, noisy(Pall.v[:, t:t + 1]))
            _, new, logits = grouped_step(den, x, code, c['prev_action'][:, t:t + 1], memory, c['fixation'][:, t:t + 1],
                                          dcache, counts, look_t=dcache['t'], grad=learn)
            clock('world_and_look')
            pi = executed(logits)
            u = torch.rand(B, 1, device=DEV, generator=draw, dtype=torch.float64)
            choice = torch.searchsorted(pi.detach().double().cumsum(-1), u).squeeze(-1).clamp(max=48)
            logps.append(pi.gather(1, choice[:, None]).squeeze(1).log())
            policies.append(pi.detach())
            choices.append(choice)
            fix = centres[choice]
            with torch.no_grad():
                dcache = den.commit(dcache, new)
                counts = np.where(valid_np[:, t], np.minimum(counts + 1, window), 0)
                both = torch.cat([c['frames'][:, t], blur[:, t - prefix]])[:, None]
                g2 = model.perception(both, fix.repeat(2, 1)[:, None]).g
                clock('crops')
                P2 = M.Percept(Pall.p[:, t:t + 1].repeat(2, 1, 1, 1), g2, Pall.v[:, t:t + 1].repeat(2, 1, 1),
                               fix.repeat(2, 1)[:, None])
                emb = model.belief.percept_embed(P2, rst[:, t:t + 1].repeat(2, 1, 1, 1))
                tok = model.belief.tokens(emb, c['reward'][:, t:t + 1].repeat(2, 1), c['terminated'][:, t:t + 1].repeat(2, 1),
                                          c['action'][:, t:t + 1].repeat(2, 1))
                seq = first[:, t:t + 1].long().repeat(2, 2)
                y, carry2 = model.belief(tok, doubled(carry), seq)
                b = y[:, 0].float()
                rewards.append((b[:B] - b[B:]).norm(dim=-1))
                carry, bp = halved(carry2, B), y[:B, 1]
                clock('belief')
    chosen = torch.stack(choices, 1)
    chunk['fixation'][:, prefix:] = centres[chosen].cpu().numpy()
    return (torch.stack(rewards, 1), torch.stack(logps, 1), torch.stack(policies, 1), chosen, Pall.p.float(),
            Pall.v.float(), clock.parts)


class Moments:
    """DreamerV3's percentile normaliser (embodied.jax.Normalize 'perc', debiased) and a running mean baseline."""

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


def train(arm, updates, smoke=False):
    """arm 'eye': the look pass chooses every window and learns from the drive; 'chooser': P1.5's chooser, unchanged
    (the matched continuation). Same start, stream, schedule, losses and seeds otherwise."""
    assert os.environ.get('MAMBA_DETERMINISTIC') == '1' and arm in ('eye', 'chooser')
    out = OUT / (arm if not smoke else f'smoke_{arm}')
    out.mkdir(parents=True, exist_ok=True)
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
        print('arm', arm, 'start update', base, 'look params', sum(p.numel() for p in new), 'micro', micro, flush=True)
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
            rec = {'update': u}
            profile = arm == 'eye' and (u == 1 or u % CFG['train']['profile_every'] == 0 or smoke)
            if arm == 'chooser':
                ctrl.prepare(chunk, stream)
            else:
                eye_tick = time.time()
                rew, logp, pi, chosen, p, v, parts = look_pass(model, cfg, chunk, carry, cache, record, update, P, True, profile)
                torch.cuda.synchronize()
                rec['look_pass_s'] = time.time() - eye_tick
                if profile:
                    rec['look_parts_s'] = parts
                for i, hist in enumerate(stream.hist):                  # these frames become later chunks' prefixes as seen
                    stream.hist[i] = [(*r[:3], *map(int, chunk['fixation'][i, -len(hist) + j])) for j, r in enumerate(hist)]
                ok = torch.as_tensor(chunk['valid'][:, P:], device=DEV)
                moments.update(rew[ok])
                mean, scale = moments.stats()
                adv = (rew - mean) / scale
                if CFG['drive']['clip'] is not None:
                    adv = adv.clamp(-CFG['drive']['clip'], CFG['drive']['clip'])
                loss = -(adv.detach() * logp)[ok].mean() * CFG['drive']['weight']
                bw = time.time()
                loss.backward()
                torch.cuda.synchronize()
                rec['look_backward_s'] = time.time() - bw
                rec['grad_look_params'] = norm([q.grad for q in model.parameters() if id(q) in look_ids])
                rec['grad_shared_from_look'] = norm([q.grad for q in model.parameters() if id(q) in world_ids])
                ent = -(pi * pi.log()).sum(-1)[ok]
                rec.update(look_loss=float(loss), reward_mean=float(rew[ok].mean()), reward_p5_p95=torch.quantile(
                    rew[ok].float(), torch.tensor([.05, .95], device=DEV)).tolist(), baseline=mean, scale=scale,
                    adv_abs_mean=float(adv[ok].abs().mean()), entropy=float(ent.mean()), entropy_uniform=float(np.log(49)),
                    max_prob=float(pi.max(-1).values[ok].mean()), drive=moments.state())
                xx, y = C.inputs(p, v, chunk, P, cfg['fixation']['chooser']['history'])   # P1.5's gaze forecast keeps its
                eligible = ok.flatten() & (xx[2] >= 0)                               # inputs; its teacher is now the eye
                ids = torch.where(eligible)[0]
                ctrl.pending, ctrl.teacher = (tuple(z.detach() for z in xx), y.detach(), ids), pi.flatten(0, 1)[ids].detach()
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
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['optimizer']['grad_clip'], error_if_nonfinite=True))
            opt.step()
            if arm == 'chooser':
                ctrl.learn(int(chunk['valid'][:, P:].sum()))
            torch.cuda.synchronize()
            rec.update({k_: float(np.mean([l[k_] for l in logs])) for k_ in logs[0]}, grad_norm=gn,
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
                torch.save({'model': model.state_dict(), 'update': u, 'drive': moments.state()}, path.with_suffix('.pt.tmp'))
                path.with_suffix('.pt.tmp').replace(path)
                print('checkpoint saved', path, flush=True)


# ---------------------------------------------------------------- readings

def load(weights):
    saved = torch.load(ROOT / CFG['start'], map_location='cpu', weights_only=False)
    cfg = saved['cfg']
    torch.manual_seed(0)
    model = M.M0(cfg).to(DEV)
    model.load_state_dict(saved['model'])
    install(model, cfg)
    if weights != 'start':
        state = torch.load(weights, map_location=DEV, weights_only=False)['model']
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith('denoiser.t3.')}, strict=False)
        assert all(k in state for k in model.state_dict()), 'checkpoint lacks model parameters'
    return model.eval(), cfg


def monitor(weights, label, smoke=False):
    model, cfg = load(weights)
    split = D.load_split(cfg)
    result = TR.monitor(model, cfg, split['monitor'], 40 if smoke else CFG['eval']['monitor_windows'])
    (OUT / 'eval').mkdir(parents=True, exist_ok=True)
    (OUT / 'eval' / f'monitor_{label}.json').write_text(json.dumps(result, indent=1) + '\n')
    print(label, json.dumps({k: result[k] for k in ('g1', 'g1_by_level', 'windows')}), flush=True)


@torch.no_grad()
def readout(weights, label, smoke=False):
    """The eye's executed policy on labelled DEV episodes from their first frame (no learning): mass and lift on windows
    covering a creature, entity-free map windows and HUD windows, by day and night (20261123_eye_drives' definition),
    and the drive's reward at the chosen windows by category."""
    S = importlib.import_module('saccade.eval.s1')
    G = importlib.import_module('saccade.eval.gates')
    S2 = importlib.import_module('artifacts.experiments.20261119_s2.s2')
    model, cfg = load(weights)
    e = CFG['eval']
    labels = dict(np.load(S.LABELS / 's0_dev_labels.npz'))
    long_ = np.flatnonzero(labels['ep_T'] >= e['readout_frames'])
    ids = np.sort(np.random.default_rng(e['readout_seed']).choice(long_, 2 if smoke else e['readout_episodes'], replace=False))
    sub = S2.sublabels(labels, ids)
    eps, grids = S.episodes(sub), G.episode_grids(sub)
    so = np.r_[0, np.cumsum(sub['ep_T'] + 1)]
    n = 64 if smoke else e['readout_frames']
    win, hud = C.WIN.numpy(), C.CENTRES.numpy()[:, 0] >= 6
    rows = {k: [] for k in ('creature_mass', 'creature_share', 'free_mass', 'free_share', 'hud_mass', 'argmax_creature',
                            'night', 'entropy', 'reward_creature', 'reward_free', 'reward_hud', 'chosen_cat')}
    for a in range(0, len(eps), 16):
        batch = list(range(a, min(a + 16, len(eps))))
        recs = [[(j, j + 1, t, 4, 4) for t in range(n)] for j in batch]
        chunk = D.gather(eps, recs)
        B = len(batch)
        carry, cache_b, record = model.belief.initial(B, DEV), torch.zeros(B, 1, cfg['belief']['width'], device=DEV), \
            model.record.zero(B, DEV)
        rew, _, pi, chosen, _, _, _ = look_pass(model, cfg, chunk, carry, cache_b, record, e['readout_seed'] + a, 0, False)
        pi, rew, chosen = pi.cpu().numpy(), rew.float().cpu().numpy(), chosen.cpu().numpy()
        for bi, j in enumerate(batch):
            for t in range(e['readout_skip'], n):
                occ = np.concatenate([grids[j]['grid'][t].reshape(63) > 0, np.zeros(18, bool)])
                cover = occ[win].any(-1)
                creature, free = cover & ~hud, ~cover & ~hud
                p = pi[bi, t]
                rows['creature_mass'].append(p[creature].sum()), rows['creature_share'].append(creature.mean())
                rows['free_mass'].append(p[free].sum()), rows['free_share'].append(free.mean())
                rows['hud_mass'].append(p[hud].sum())
                rows['argmax_creature'].append(bool(creature[p.argmax()]) if creature.any() else np.nan)
                rows['night'].append(sub['s_light'][so[j] + t] < 0.5)
                rows['entropy'].append(float(-(p * np.log(p)).sum()))
                cat = 'creature' if creature[chosen[bi, t]] else 'hud' if hud[chosen[bi, t]] else 'free'
                rows['chosen_cat'].append(cat)
                for name in ('creature', 'free', 'hud'):
                    rows[f'reward_{name}'].append(rew[bi, t] if cat == name else np.nan)
    z = {k: np.asarray(v, dtype=float if k != 'chosen_cat' else object) for k, v in rows.items()}
    out = {}
    for period, m in (('day', z['night'] == 0), ('night', z['night'] == 1)):
        seen = m & (z['creature_share'] > 0)
        out[period] = {
            'frames': int(m.sum()), 'frames_with_creature': int(seen.sum()),
            'creature_mass_when_in_view': float(z['creature_mass'][seen].mean()),
            'creature_uniform_when_in_view': float(z['creature_share'][seen].mean()),
            'creature_lift': float((z['creature_mass'][seen] / z['creature_share'][seen]).mean()),
            'free_lift': float((z['free_mass'][m] / z['free_share'][m]).mean()),
            'hud_lift': float((z['hud_mass'][m] / hud.mean()).mean()),
            'argmax_on_creature_when_in_view': float(np.nanmean(z['argmax_creature'][seen])),
            'entropy': float(z['entropy'][m].mean()), 'entropy_uniform': float(np.log(49)),
            'drive_by_chosen_category': {name: float(np.nanmean(z[f'reward_{name}'][m])) for name in ('creature', 'free', 'hud')}}
    (OUT / 'eval').mkdir(parents=True, exist_ok=True)
    (OUT / 'eval' / f'readout_{label}.json').write_text(json.dumps(out, indent=1) + '\n')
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
    # (5) grouped streaming = chunked denoiser with episode masks, across an episode start in stream 1 at frame 3
    with torch.no_grad():
        episode = torch.tensor([[1] * n_frames, [1, 1, 1, 2, 2, 2]])
        valid = torch.ones(B, n_frames, dtype=torch.bool)
        codes = torch.full((B, n_frames), code[0, 0].item())
        chunked = den(x_all, codes, act, mem_all, fix, episode, valid)
        cache, counts, worst = den.new_cache(), np.zeros(B, int), 0.0
        first = (episode != torch.cat([episode[:, :1] * 0, episode[:, :-1]], 1)).numpy()
        for t in range(n_frames):
            counts[first[:, t]] = 0
            out, new, _ = grouped_step(den, tuple(z[:, t:t + 1] for z in x_all), codes[:, t:t + 1], act[:, t:t + 1],
                                       tuple(z[:, t:t + 1] for z in mem_all), fix[:, t:t + 1], cache, counts)
            cache = den.commit(cache, new)
            counts = np.minimum(counts + 1, den.window)
            worst = max(worst, max(float((a_[:, 0] - b_[:, t]).abs().max()) for a_, b_ in zip(out, chunked)))
        report['grouped_streaming_vs_chunked_max_abs'] = worst
    print(json.dumps(report, indent=1), flush=True)
    (OUT).mkdir(parents=True, exist_ok=True)
    (OUT / 'check.json').write_text(json.dumps(report, indent=1) + '\n')
    assert report['look_vs_reference_max_abs'] < 1e-4 and report['world_vs_reference_max_abs'] < 1e-4
    assert report['look_logits_glimpse_swap_bit_equal'] and report['world_outputs_bit_equal_after_look_change']
    assert not report['gradient_outside_blocks_and_look']
    assert report['grouped_streaming_vs_chunked_max_abs'] < 1e-4


if __name__ == '__main__':
    if ARGS[0] == 'check':
        check()
    elif ARGS[0] == 'train':
        train(ARGS[1], int(ARGS[2]), smoke='smoke' in ARGS)
    elif ARGS[0] == 'monitor':
        monitor(ARGS[1] if ARGS[1] == 'start' else Path(ARGS[1]), ARGS[2], smoke='smoke' in ARGS)
    elif ARGS[0] == 'readout':
        readout(ARGS[1] if ARGS[1] == 'start' else Path(ARGS[1]), ARGS[2], smoke='smoke' in ARGS)
    else:
        raise SystemExit(__doc__)
