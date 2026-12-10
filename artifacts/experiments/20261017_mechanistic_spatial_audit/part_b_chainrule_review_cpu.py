"""Independent CPU proof of the memory-bounded Part B chain rule.

This is a reduced-dimensional mathematical validation, not a model experiment.
No GPU, training, optimizer step, archive frame read, or active source mutation.
Actual source projector, SIGReg and PatchPredictor classes are AST-extracted.
"""
from __future__ import annotations

import ast
import argparse
from contextlib import nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[3]
LEWM = ROOT / "d4mj/lewm.py"
SPATIAL = ROOT / "artifacts/experiments/20261016_spatial_encoder/spatial_encoder.py"
D, P, B, T, K = 12, 9, 8, 4, 4
TERMS = ("cls_pred", "cls_sigreg", "patch_input", "patch_target", "router", "patch_sigreg")
SETTINGS = SimpleNamespace(projector_hidden=24, bn_eps=1e-5, bn_momentum=.1, latent_dim=D)


def extracted(path, name):
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == name)
    ns = {"torch": torch, "nn": nn, "F": F, "Tensor": torch.Tensor, "EncoderSettings": object, "D": D, "P": P}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


Projector = extracted(LEWM, "LeWMProjector")
SIGReg = extracted(LEWM, "SIGReg")
PatchPredictor = extracted(SPATIAL, "PatchPredictor")


class Backbone(nn.Module):
    """Frame-independent residual attention, with FP32 residuals under BF16 AMP."""
    def __init__(self):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, P + 1, D) * .01)
        self.embed = nn.Linear(D, D)
        self.attn = nn.MultiheadAttention(D, 3, dropout=0, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.norm = nn.LayerNorm(D)

    def forward(self, x):
        h = x + self.embed(x) + self.pos
        h = h + self.attn(h, h, h, need_weights=False)[0]
        return self.norm(h + self.ff(h))


class World(nn.Module):
    """Causal teacher path ending in the real whole-cohort BN projector."""
    def __init__(self):
        super().__init__()
        self.pair = nn.Linear(D, D)
        self.act = nn.Embedding(17, D)
        self.projector = Projector(D, SETTINGS)

    def forward(self, z, actions):
        h = (self.pair(z[:, :-1]) + self.act(actions)).cumsum(1)
        return self.projector(h.reshape(-1, D)).reshape(B, T - 1, D)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        self.cls_projector = Projector(D, SETTINGS)
        self.patch_projector = Projector(D, SETTINGS)
        self.world = World()
        self.predictor = PatchPredictor(K, layers=2)


def amp(dtype):
    return torch.autocast("cpu", dtype=dtype) if dtype == torch.bfloat16 else nullcontext()


def flat(gs, params):
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().reshape(-1) for p, g in zip(params, gs)])


def error(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / a.norm().clamp_min(1e-20))


def directions(seed, n=16):
    d = torch.randn(D, n, generator=torch.Generator().manual_seed(seed))
    return d / d.norm(dim=0, keepdim=True)


DC, DP = directions(91), directions(92)
PICK = torch.randperm(B * P, generator=torch.Generator().manual_seed(93))[:16]


def six_terms(toy, h, actions, dtype):
    with amp(dtype):
        zc = toy.cls_projector(h[:, 0]).reshape(B, T, D)
        zp = toy.patch_projector(h[:, 1:].reshape(-1, D)).reshape(B, T, P, D)
        pc = toy.world(zc, actions)
        prev, cur, target = (zp[:, a:b].flatten(0, 1) for a, b in ((0, 2), (1, 3), (2, 4)))
        candidates, router = toy.predictor(prev, cur, actions[:, 1:3].flatten())
    target32, cand32 = target.float(), candidates.float()
    best = (cand32 - target32[:, :, None]).square().mean(-1).argmin(-1)
    selected = lambda x: x.gather(-1, best[..., None]).mean()
    reg = SIGReg(17, 16)
    return {
        "cls_pred": (pc.float() - zc[:, 1:].float()).square().mean(),
        "cls_sigreg": .09 * reg(zc.float().transpose(0, 1), directions=DC),
        "patch_input": selected((cand32 - target32.detach()[:, :, None]).square().mean(-1)),
        "patch_target": selected((cand32.detach() - target32[:, :, None]).square().mean(-1)),
        "router": .1 * F.cross_entropy(router.float().flatten(0, 1), best.flatten()),
        "patch_sigreg": .09 * B / len(PICK) * reg(zp.float().permute(1, 0, 2, 3).reshape(T, B * P, D)[:, PICK], directions=DP),
    }


def monolithic(toy, x, actions, dtype):
    params = list(toy.backbone.parameters())
    with amp(dtype):
        h = toy.backbone(x)
    vals = six_terms(toy, h, actions, dtype)
    gs = {name: flat(torch.autograd.grad(loss, params, retain_graph=True), params) for name, loss in vals.items()}
    return vals, gs, h.detach().clone()


def staged(toy, x, actions, dtype, pred_mb=3, vit_mb=5):
    params = list(toy.backbone.parameters())
    with torch.no_grad(), amp(dtype):
        extracted_h = torch.cat([toy.backbone(x[s:s + vit_mb]) for s in range(0, len(x), vit_mb)])
    h = extracted_h.detach().requires_grad_(True)
    with amp(dtype):
        zc = toy.cls_projector(h[:, 0]).reshape(B, T, D)
        zp = toy.patch_projector(h[:, 1:].reshape(-1, D)).reshape(B, T, P, D)
    cz, pz = zc.detach().requires_grad_(True), zp.detach().requires_grad_(True)
    with amp(dtype):
        pc = toy.world(cz, actions)
    reg = SIGReg(17, 16)
    cv = {
        "cls_pred": (pc.float() - cz[:, 1:].float()).square().mean(),
        "cls_sigreg": .09 * reg(cz.float().transpose(0, 1), directions=DC),
    }
    gz = {name: torch.autograd.grad(loss, cz, retain_graph=True)[0].detach() for name, loss in cv.items()}
    gz.update({name: torch.zeros_like(pz) for name in TERMS[2:]})
    vals = {name: float(loss.detach()) for name, loss in cv.items()}
    vals.update({name: 0. for name in TERMS[2:]})
    denom = B * 2 * P
    for s in range(0, B, pred_mb):
        v = pz[s:s + pred_mb]
        prev, cur, target = (v[:, a:b].flatten(0, 1) for a, b in ((0, 2), (1, 3), (2, 4)))
        with amp(dtype):
            candidates, router = toy.predictor(prev, cur, actions[s:s + pred_mb, 1:3].flatten())
        target32, cand32 = target.float(), candidates.float()
        best = (cand32 - target32[:, :, None]).square().mean(-1).argmin(-1)
        selected = lambda x: x.gather(-1, best[..., None]).sum() / denom
        vls = {
            "patch_input": selected((cand32 - target32.detach()[:, :, None]).square().mean(-1)),
            "patch_target": selected((cand32.detach() - target32[:, :, None]).square().mean(-1)),
            "router": .1 * F.cross_entropy(router.float().flatten(0, 1), best.flatten(), reduction="sum") / denom,
        }
        for name, loss in vls.items():
            gz[name] += torch.autograd.grad(loss, pz, retain_graph=True)[0].detach()
            vals[name] += float(loss.detach())
    # Chunk directions with the exact mean weighting, holding patch picks fixed.
    regvals = pz.float().permute(1, 0, 2, 3).reshape(T, B * P, D)[:, PICK]
    for s in range(0, DP.shape[1], 5):
        dr = DP[:, s:s + 5]
        loss = .09 * B / len(PICK) * SIGReg(17, len(dr[0]))(regvals, directions=dr) * len(dr[0]) / DP.shape[1]
        gz["patch_sigreg"] += torch.autograd.grad(loss, pz, retain_graph=True)[0].detach()
        vals["patch_sigreg"] += float(loss.detach())
    gh = {}
    for name in TERMS:
        z = zc if name in cv else zp
        gh[name] = torch.autograd.grad(z, h, grad_outputs=gz[name], retain_graph=True)[0].detach()
    # Recompute only the stateless backbone, preserving the actual hidden edge dtype.
    gp = {name: torch.zeros(sum(p.numel() for p in params)) for name in TERMS}
    for s in range(0, len(x), vit_mb):
        with amp(dtype):
            hh = toy.backbone(x[s:s + vit_mb])
        for name in TERMS:
            gp[name] += flat(torch.autograd.grad(hh, params, grad_outputs=gh[name][s:s + vit_mb], retain_graph=True), params)
    return vals, gp, extracted_h


def metric_values(h, group, src, pers, probe):
    z = F.layer_norm(h[:, 1:], (D,)).reshape(-1, 2, P, D)
    num = (z[:, 1][pers] - z[:, 0][:, src][pers]).square().sum()
    den = (z[:, 1][pers] - z[:, 0][pers]).square().sum()
    xx = z.reshape(-1, D)
    labels = group.repeat_interleave(2, dim=0).reshape(-1)
    pos = torch.arange(P).repeat(len(z) * 2)
    def rss(g, n):
        counts = torch.bincount(g, minlength=n).to(xx)
        sums = torch.zeros(n, D).index_add_(0, g, xx)
        return -(sums.square().sum(-1) / counts.clamp_min(1)).sum()
    tss = xx.square().sum() - xx.sum(0).square().sum() / len(xx)
    a3 = (rss(labels, 3) - rss(labels * P + pos, 3 * P)) / tss
    target = (labels == 1).float()
    ploss = ((xx @ probe) - target).square().mean()
    return {"A1": num / den, "A3": a3, "probe": ploss}, (num, den)


def metric_test(toy, x, dtype):
    # 16 paired transitions. Use arbitrary fixed source map and label cohorts;
    # this tests the streamed VJP mathematics, not camera inference quality.
    x = x[:32]
    group = torch.arange(len(x) // 2 * P).reshape(-1, P) % 3
    src = torch.arange(P).roll(1)
    pers = torch.ones(len(x) // 2, P, dtype=torch.bool)
    probe = torch.linspace(-.4, .4, D)
    params = list(toy.backbone.parameters())
    with amp(dtype):
        h = toy.backbone(x)
    vals, _ = metric_values(h, group, src, pers, probe)
    direct = {name: flat(torch.autograd.grad(v, params, retain_graph=True), params) for name, v in vals.items()}
    with torch.no_grad(), amp(dtype):
        saved = torch.cat([toy.backbone(x[s:s + 6]) for s in range(0, len(x), 6)])
    leaf = saved.detach().requires_grad_(True)
    lv, nd = metric_values(leaf, group, src, pers, probe)
    token_grads = {name: torch.autograd.grad(v, leaf, retain_graph=True)[0].detach() for name, v in lv.items()}
    # Independent streamed-ratio construction, GLOBAL N,D constants.
    z = F.layer_norm(leaf[:, 1:], (D,)).reshape(-1, 2, P, D)
    N, Dn = (q.detach() for q in nd)
    ls = 0.
    for s in range(0, len(z), 3):
        a, b = z[s:s + 3, 0], z[s:s + 3, 1]
        mask = pers[s:s + 3]
        nc = (b[mask] - a[:, src][mask]).square().sum()
        dc = (b[mask] - a[mask]).square().sum()
        ls = ls + nc / Dn - N / Dn.square() * dc
    streamed_token = torch.autograd.grad(ls, leaf)[0].detach()
    out = {name: torch.zeros_like(next(iter(direct.values()))) for name in vals}
    for s in range(0, len(x), 5):
        with amp(dtype):
            hh = toy.backbone(x[s:s + 5])
        for name in vals:
            out[name] += flat(torch.autograd.grad(hh, params, grad_outputs=token_grads[name][s:s + 5], retain_graph=True), params)
    return {"parameter_gradient_relative_errors": {n: error(direct[n], out[n]) for n in vals},
            "A1_streamed_global_ratio_token_gradient_relative_error": error(token_grads["A1"], streamed_token)}


def actual_vit_test():
    """Actual source ViT-12/192 with block checkpointing, synthetic four frames."""
    settings = SimpleNamespace(**json.loads((ROOT / "d4mj/recipes/lewm_mamba_raw.json").read_text())["encoder"])
    config = SimpleNamespace(encoder=settings)
    node = next(n for n in ast.parse(LEWM.read_text()).body if isinstance(n, ast.ClassDef) and n.name == "LeWMEncoder")
    ns = {"torch": torch, "nn": nn, "Tensor": torch.Tensor, "LeWMConfig": object, "LeWMProjector": Projector}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(LEWM), "exec"), ns)
    torch.manual_seed(729)
    encoder = ns["LeWMEncoder"](config).train()
    params = list(encoder.backbone.parameters())
    frames = torch.randint(256, (4, 63, 63, 3), dtype=torch.uint8)
    def hidden(fr):
        pixels = fr.permute(0, 3, 1, 2).contiguous().float() / 255.
        pixels = (pixels - encoder.pixel_mean) / encoder.pixel_std
        return encoder.backbone(pixels, interpolate_pos_encoding=True).last_hidden_state
    reports = {}
    for dtype in (torch.float32, torch.bfloat16):
        with amp(dtype):
            hh = hidden(frames)
        saved = hh.detach().clone()
        cotangent = torch.randn(hh.shape, generator=torch.Generator().manual_seed(730))
        direct = flat(torch.autograd.grad(hh, params, grad_outputs=cotangent), params)
        total = torch.zeros_like(direct)
        pieces = []
        for s in range(0, len(frames), 2):
            with amp(dtype):
                micro = hidden(frames[s:s + 2])
            pieces.append(micro.detach().clone())
            total += flat(torch.autograd.grad(micro, params, grad_outputs=cotangent[s:s + 2]), params)
        report = {"hidden_dtype": str(saved.dtype), "hidden_microbatch_relative_error": error(saved, torch.cat(pieces)),
                  "backbone_parameter_gradient_relative_error": error(direct, total),
                  "CLS_projector_BN_num_batches": int(encoder.projector[1].num_batches_tracked)}
        assert report["backbone_parameter_gradient_relative_error"] < (2e-5 if dtype == torch.float32 else .035), report
        assert report["CLS_projector_BN_num_batches"] == 0
        reports[str(dtype)] = report
    return {"depth": settings.depth, "width": settings.width, "frames": 4, "ViT_microbatch_frames": 2,
            "checkpoint_blocks_enabled": settings.checkpoint_blocks, "dropout": settings.dropout,
            "results": reports, "scope": "Actual source backbone topology/normalization and nonreentrant checkpointing on synthetic CPU frames; not original CUDA-kernel replay."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--actual-vit", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(721)
    initial = Toy().train()
    x = torch.randn(B * T, P + 1, D)
    actions = torch.randint(17, (B, T - 1))
    reports = {}
    for dtype in (torch.float32, torch.bfloat16):
        one, two = copy.deepcopy(initial), copy.deepcopy(initial)
        vals1, g1, h1 = monolithic(one, x, actions, dtype)
        vals2, g2, h2 = staged(two, x, actions, dtype)
        checks = {"hidden_dtype": str(h1.dtype), "hidden_microbatch_relative_error": error(h1, h2),
                  "loss_absolute_errors": {n: abs(float(vals1[n].detach()) - vals2[n]) for n in TERMS},
                  "gradient_relative_errors": {n: error(g1[n], g2[n]) for n in TERMS},
                  "BN_num_batches": {name: int(m.num_batches_tracked) for name, m in two.named_modules() if isinstance(m, nn.BatchNorm1d)},
                  "metric_streaming": metric_test(copy.deepcopy(initial), x, dtype)}
        limit = 2e-5 if dtype == torch.float32 else .035
        assert max(checks["gradient_relative_errors"].values()) < limit, checks
        assert max(checks["metric_streaming"]["parameter_gradient_relative_errors"].values()) < limit, checks
        assert checks["metric_streaming"]["A1_streamed_global_ratio_token_gradient_relative_error"] < 2e-6
        assert set(checks["BN_num_batches"].values()) == {1}
        reports[str(dtype)] = checks
    result = {"test": "independent reduced-dimensional chain-rule validation", "status": "passed", "CPU_only": True,
              "threads": torch.get_num_threads(), "actual_source_classes": ["LeWMProjector", "SIGReg", "PatchPredictor"],
              "toy_dimensions": {"B": B, "T": T, "P": P, "D": D}, "results": reports,
              "limits": ["Not validation of a particular implementation file, checkpoint mapping, Mamba CUDA kernels, or full-shape numerical parity.",
                         "BF16 microbatch GEMM/attention reductions may differ; reported tolerances are numerical, not an exact historical replay."],
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(), LEWM, SPATIAL)}}
    if args.actual_vit:
        result["actual_source_ViT_validation"] = actual_vit_test()
    out = ROOT / "artifacts/eda/mechanistic_spatial_audit_v1/part_b_chainrule_review_cpu.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
