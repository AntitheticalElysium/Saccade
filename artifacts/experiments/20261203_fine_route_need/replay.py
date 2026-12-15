"""Bounded CPU interventions on past-glimpse attention in a frozen world."""
import argparse
from contextlib import contextmanager
import importlib
import math
import sys

import numpy as np
import torch
from torch.nn import functional as F

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
W = importlib.import_module("artifacts.experiments.20261203_fine_route_need.witness")
R, M, E, C, D, OUT = W.R, W.M, W.E, W.C, W.D, W.OUT
PC = importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.probe")
RECENT = importlib.import_module("artifacts.experiments.20261203_eye_routes.recent")
REGIMES = ((1, False), (4, False), (16, False), (1, True), (16, True))


@contextmanager
def change_attention(den, crop_cells, probe, odds, remove_coarse):
    """Touch native streaming physical queries only, after the keys are written."""
    original = F.scaled_dot_product_attention
    per_frame = M.N + M.G + 1 + den.K
    n_batch = len(crop_cells)
    masses = []

    def sdpa(q, k, v, *args, attn_mask=None, **kwargs):
        length = k.shape[-2]
        if q.shape[-2] != len(den.phys) or length <= per_frame:
            return original(q, k, v, *args, attn_mask=attn_mask, **kwargs)
        heads = q.shape[0] // n_batch
        past = length // per_frame - 1
        source = (past - 1) * per_frame + M.N
        assert q.shape[1] == 1 and length % per_frame == 0 and past >= 1
        assert attn_mask.dtype == torch.bool and attn_mask[..., source:source+M.G].all()
        logits_mask = torch.zeros((n_batch, length), dtype=q.dtype)
        to_mask = torch.nonzero(remove_coarse).flatten()
        physical = crop_cells[to_mask, None, :] + torch.arange(past)[None, :, None] * per_frame
        logits_mask[to_mask[:, None], physical.flatten(1)] = -torch.inf
        logits_mask[:, source:source+M.G] = odds.log().to(q.dtype)[:, None]
        bias = logits_mask.repeat_interleave(heads, 0)[:, None, None, :]
        live_mask = bias.masked_fill(~attn_mask, -torch.inf)
        qi = probe.repeat_interleave(heads)
        read = q[torch.arange(len(qi)), 0, qi]
        score = torch.einsum("bd,bkd->bk", read.float(), k[:, 0].float()) / math.sqrt(q.shape[-1])
        weights = (score + live_mask[:, 0, 0].float()).softmax(-1)
        mass = weights[:, source:source+M.G].sum(-1).reshape(n_batch, heads)
        masses.append(torch.stack((mass.mean(-1), mass.max(-1).values), -1))
        same = (odds == 1).all() and not remove_coarse.any()
        used_mask = attn_mask if same else live_mask
        return original(q, k, v, *args, attn_mask=used_mask, **kwargs)

    F.scaled_dot_product_attention = sdpa
    try:
        yield masses
    finally:
        F.scaled_dot_product_attention = original


def generator(seed):
    return torch.Generator(device="cpu").manual_seed(int(seed))


def fork(model, cfg, data, obs, rin, rst, hist_b, carry, t, rows, ep, native_only=False):
    den = model.denoiser
    n = len(rows)
    fix = C.CENTRES[[row[1] for row in rows]]
    cells = M.window(fix)
    probe = cells[torch.arange(n), torch.as_tensor([row[2] for row in rows])]
    repeat = lambda z: z.expand(n, *z.shape[1:])
    at = lambda z, i: repeat(z[:, i:i+1])
    crop = M.crop(repeat(data["frames"][:, t]), fix)
    sharp = E.fovea(model.perception, crop)
    blur = E.fovea(model.perception, E.blurred_crop(crop, model.perception.acuity))
    shuffled = sharp.roll(1, dims=-2)

    def after_look(glimpse):
        flat = M.Percept(at(obs.p, t)[:, 0], glimpse, at(obs.v, t)[:, 0], fix)
        em = model.belief.percept_embed(flat, at(rst, t)[:, 0])
        tok = model.belief.tokens(em[:, None], *(at(data[k], t) for k in ("reward", "terminated", "action")))
        q, _ = model.belief(tok, M.carry_rows(carry, torch.zeros(n, dtype=torch.long)))
        return q[:, 1:2]
    after = [after_look(g) for g in (sharp, blur)]
    reward = torch.stack([-model.outcome.reward_logp(model.outcome.features(b[:, 0], None),
                                                  at(data["reward"], t+1)[:, 0]) for b in after], 1)
    belief_fine, belief = [model.belief.memory(b) for b in after]

    steps, context = den.k_max, cfg["edm"]["shortcut"]["context_signal"]
    prefix = range(t-8, t)
    noise = generator(120441 + ep*307 + t)
    def context_input(z):
        x = z[:, prefix]
        jitter = torch.randn(x.shape, generator=noise)
        return (context / steps) * x + (1 - context / steps) * jitter
    inputs = tuple(context_input(z) for z in obs.parts())
    code = torch.full((1, 8), M.shortcut_code(context, steps.bit_length()-1, steps))
    prefix_cache = RECENT.prefix_cache(den, inputs, code, data["prev_action"][:, prefix],
                                      (hist_b[:, prefix], rin[:, prefix]), obs.fix[:, prefix])
    cache = dict(t=prefix_cache["t"], kv=[tuple(repeat(z) for z in pair) for pair in prefix_cache["kv"]])
    optical = (sharp, blur) if native_only else (sharp, blur, shuffled)
    written = [M.context_pass(den, (at(obs.p, t), g[:, None], at(obs.v, t)),
                              at(data["prev_action"], t), (at(hist_b, t), at(rin, t)),
                              fix[:, None], cache, cfg, generator(120442 + ep*307 + t))
               for g in optical]
    assert all(a["t"] == 9 and a["kv"][0][0].shape[1] == den.window for a in written)

    ctx = (belief, at(rin, t+1))
    action = at(data["prev_action"], t+1)
    fixed = at(obs.fix, t+1)
    _, ev, _ = M.shortcut_ladder(cfg)
    code = torch.full((n, 1), M.shortcut_code(0, ev, steps))
    target = at(obs.p, t+1)[:, 0].float()
    def target_noise(draw):
        rng = generator(120451 + 997*ep + 7*t + draw)
        return tuple(repeat(torch.randn(z[:, :1].shape, generator=rng))
                     if i != 1 else torch.zeros_like(at(z, t+1)) for i, z in enumerate(obs.parts()))
    if native_only:
        losses = []
        for draw in range(2):
            noisy = target_noise(draw)
            p = torch.stack([den.step(noisy,code,action,ctx,fixed,a)[0][0][:,0].float() for a in written], 1)
            losses.append((p-target[:,None]).square().mean(-1))
        return dict(loss=torch.stack(losses).mean(0).numpy(),cells=cells.numpy(),target_cell=probe.numpy())
    predictions, traces, belief_preds = [], [], []
    variants = [(m, i, odds, mask) for m, (odds, mask) in enumerate(REGIMES)
                for i in range(3 if odds in (1, 16) and not mask else 2)]
    mi, oi, odds, mask = (torch.tensor(x) for x in zip(*variants))
    count = len(variants)
    pack = lambda z: z.repeat(count, *([1] * (z.ndim - 1)))
    packed_cache = dict(t=written[0]["t"], kv=[tuple(torch.cat([written[i]["kv"][l][q] for i in oi])
                                               for q in range(2)) for l in range(len(written[0]["kv"]))])
    packed_ctx = tuple(pack(z) for z in ctx)
    parity = 0.
    for draw in range(2):
        noisy = target_noise(draw)
        belief_ctx = (belief_fine, ctx[1])
        belief_preds.append(torch.stack([den.step(noisy, code, action, belief_ctx, fixed, p)[0][0][:, 0].float()
                                         for p in written[:2]], 1))
        layer_count = sum(b.temporal for b in den.blocks)
        with change_attention(den, pack(cells), pack(probe), odds.repeat_interleave(n), mask.repeat_interleave(n)) as mass:
            out, _ = den.step(tuple(pack(z) for z in noisy), pack(code), pack(action), packed_ctx, pack(fixed), packed_cache)
        assert len(mass) == layer_count
        output = out[0][:, 0].float().unflatten(0, (count,n)).transpose(0,1)
        a = torch.stack(mass, 1).unflatten(0, (count,n)).transpose(0,1)
        p = torch.full((n,len(REGIMES),3,*output.shape[2:]),torch.nan)
        trace = torch.full((n,len(REGIMES),3,layer_count,2),torch.nan)
        p[:,mi,oi] = output
        trace[:,mi,oi] = a
        if ep == 0:
            for i, k in enumerate(written):
                ref, _ = den.step(noisy, code, action, ctx, fixed, k)
                parity = max(parity, float((ref[0][:, 0].float() - p[:, 0, i]).abs().max()))
        predictions.append(p)
        traces.append(trace)

    preds = torch.stack(predictions)
    losses = (preds - target[None, :, None, None]).square().mean(-1).mean(0)
    shifts = (preds[:, :, :, 0] - preds[:, :, :, 1]).square().mean(-1).mean(0).sqrt()
    belief_loss = (torch.stack(belief_preds) - target[None, :, None]).square().mean(-1).mean(0)
    return dict(loss=losses.numpy(), shifts=shifts.numpy(),
                belief_loss=belief_loss.numpy(), reward=reward.float().numpy(),
                attention=torch.stack(traces).mean(0).numpy(), cells=cells.numpy(),
                target_cell=probe.numpy(), parity=np.full(n, parity))


@torch.no_grad()
def run(smoke, start=0, stop=48, name="replay", blur_history=False):
    torch.set_num_threads(2)
    assert R.DEV.type == "cpu"
    M.FunctionalMamba3.forward = PC.REF.mamba3_cpu
    model, cfg = R.load(W.PATH, True)
    _, eps, _, _, _ = E.readout_panel(cfg, False)
    if smoke:
        rows = {0: [(32, 17, 4, 1, 0)]}
    else:
        with np.load(OUT / "witness.npz") as z:
            rows = {}
            for n, c, k in z["chosen"]:
                ep = z["ep"][n]
                if start <= ep < stop and (not blur_history or (ep % 2 == 0 and k == 1)):
                    rows.setdefault(ep, []).append((z["ts"][n], z["win"][n], c, k, n))
    results = []
    for j, (e, plan) in enumerate(rows.items()):
        length = max(row[0] for row in plan) + 2
        rng = np.random.default_rng([120440, e])
        fixes = C.CENTRES[rng.integers(49, size=length)].numpy()
        raw = D.gather(eps, [[(int(e), 1, i, *fixes[i]) for i in range(length)]])
        data = R.TR.tensors(raw, R.DEV)
        with W.amp():
            obs = model.perception(data["frames"], data["fixation"])
            if blur_history:
                crops = M.crop(data["frames"][0],obs.fix[0])
                g = E.fovea(model.perception, E.blurred_crop(crops,model.perception.acuity))
                obs = M.Percept(obs.p,g[None],obs.v,obs.fix)
            rin, rst = model.record.scan(obs.p, data["first"], model.record.zero(1))
            emb = model.belief.percept_embed(obs, rst)
            tokens = model.belief.tokens(emb, *(data[k] for k in ("reward", "terminated", "action")))
            carry = model.belief.initial(1)
            y, _ = model.belief(tokens, carry)
            b = model.belief.memory(torch.cat((torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]), 1))
            last = 0
            for t in sorted({row[0] for row in plan}):
                _, carry = model.belief(tokens[:, 2*last:2*t], carry)
                last = t
                active = [row for row in plan if row[0] == t]
                z = fork(model,cfg,data,obs,rin,rst,b,carry,t,active,e,native_only=blur_history)
                z.update(ep=np.full(len(active), e), ts=np.full(len(active), t),
                         kind=np.array([row[3] for row in active]), witness_index=np.array([row[4] for row in active]))
                results.append(z)
        if j % 4 == 0 or j+1 == len(rows):
            print("replay", j+1, len(rows), "rows", sum(len(z["ep"]) for z in results), flush=True)
            if not smoke:
                partial = {k: np.concatenate([z[k] for z in results]) for k in results[0]}
                staged = OUT / (name + ".tmp.npz")
                np.savez(staged, **partial)
                staged.replace(OUT / (name + "_partial.npz"))
    data = {k: np.concatenate([z[k] for z in results]) for k in results[0]}
    np.savez(OUT / (("smoke" if smoke else name) + ".npz"), **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=48)
    parser.add_argument("--name",default="replay")
    parser.add_argument("--blur-history",action="store_true")
    args=parser.parse_args(ARGS)
    run(args.smoke,args.start,args.stop,args.name,args.blur_history)
