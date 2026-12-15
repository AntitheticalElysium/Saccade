"""Checkpoint-local patch-objective anatomy on the fixed CPU token panel.

No ViT construction/backward, fitting, optimizer steps, simulator or GPU use.
Private train-mode projector BN consumes the full B128/T4 cohort. Predictor
microbatches preserve the full objective denominators. Source classes are AST
loaded without importing the training entry point. See PROTOCOL.md, assay A.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/eda/mechanistic_spatial_audit_v1"
SE_SOURCE = ROOT / "artifacts/experiments/20261016_spatial_encoder/spatial_encoder.py"
LEWM_SOURCE = ROOT / "d4mj/lewm.py"
sys.path.insert(0, str(ROOT))
from d4mj.config import load_recipe

D, P, K = 192, 81, 4
SIG_N, SIG_PROJ, SIG_KNOTS = 512, 1024, 17
SIG_WEIGHT, ROUTER_WEIGHT = 0.09 * 128 / SIG_N, 0.1
MAIN_TERMS = ("mse_input", "mse_target", "router_weighted", "sigreg_weighted")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def source_class(path, name):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    namespace = {"torch": torch, "nn": nn, "F": F, "Tensor": torch.Tensor,
                 "EncoderSettings": object, "D": D, "P": P}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


PatchPredictor = source_class(SE_SOURCE, "PatchPredictor")
LeWMProjector = source_class(LEWM_SOURCE, "LeWMProjector")
SIGReg = source_class(LEWM_SOURCE, "SIGReg")


def flatten_grads(gs, params):
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                      for g, p in zip(gs, params)])


def relative_error(a, b):
    return float((a.double() - b.double()).norm() / a.double().norm().clamp_min(1e-20))


def vector_report(terms, primary=MAIN_TERMS):
    total = sum(terms[n] for n in primary)
    den = float(total.double().square().sum())
    norm = math.sqrt(den)
    res = {"total_norm": norm, "primary_partition": list(primary), "terms": {}, "cosines": {}}
    for name, x in terms.items():
        xx = float(x.double().square().sum())
        xn = math.sqrt(xx)
        res["terms"][name] = {
            "norm": xn, "norm_ratio_not_share": xn / norm if norm else None,
            "additive_projection_on_total": float(torch.dot(x.double(), total.double())) / den if den else None,
        }
        res["cosines"][name] = {}
        for other, y in terms.items():
            yn = float(y.double().norm())
            res["cosines"][name][other] = float(torch.dot(x.double(), y.double())) / (xn * yn) if xn and yn else None
    res["primary_projection_sum"] = sum(res["terms"][n]["additive_projection_on_total"] for n in primary) if den else None
    return res


def leaf_report(g):
    return {"norm": float(g.double().norm()),
            "frame_norms": [float(g[:, t].double().norm()) for t in range(g.shape[1])],
            "finite": bool(torch.isfinite(g).all())}


def chunked_sigreg(values, directions, chunk):
    """Exact full-direction mean, with each direction chunk freed after its VJP."""
    leaf = values.detach().requires_grad_(True)
    gradient = torch.zeros_like(leaf)
    scalar = 0.0
    for start in range(0, directions.shape[1], chunk):
        dr = directions[:, start:start + chunk]
        weight = dr.shape[1] / directions.shape[1]
        loss = SIGReg(SIG_KNOTS, dr.shape[1])(leaf, directions=dr) * weight
        gradient += torch.autograd.grad(loss, leaf)[0].detach()
        scalar += float(loss.detach())
    return scalar, gradient


def masks_for_panel(panel, b):
    layouts = panel["layouts"].bool()
    valid = panel["layouts_valid"].bool()
    if valid.ndim == 1:
        valid = valid[:, None].expand(-1, 4)
    assert layouts.shape == (b, 4, 63, 4) and valid.shape == (b, 4)
    known = (valid[:, 1:3] & valid[:, 2:4]).reshape(-1)
    cur = layouts[:, 1:3].flatten(0, 1)
    tgt = layouts[:, 2:4].flatten(0, 1)
    n = 2 * b
    pos = torch.arange(P)[None].expand(n, -1)
    ordinary_map = (pos < 63) & (pos != 31)
    km = known[:, None].expand(-1, P)
    any_mob = torch.zeros(n, P, dtype=torch.bool)
    any_mob[:, :63] = cur.any(-1) | tgt.any(-1)
    partition = {
        "mob_related": ordinary_map & km & any_mob,
        "other_known_map": ordinary_map & km & ~any_mob,
        "unknown_map": ordinary_map & ~km,
        "player": pos == 31,
        "hud": pos >= 63,
    }
    assert torch.stack(list(partition.values())).sum(0).eq(1).all()
    extra = {}
    for j, name in enumerate(("zombie", "cow", "skeleton", "arrow")):
        present = torch.zeros(n, P, dtype=torch.bool)
        changed = torch.zeros_like(present)
        present[:, :63] = tgt[..., j]
        changed[:, :63] = cur[..., j] != tgt[..., j]
        extra[f"{name}_target"] = present & km & ordinary_map
        extra[f"{name}_screen_change"] = changed & km & ordinary_map
    health = panel["health"]
    assert "incoming health delta" in panel["health_semantics"].lower()
    hvalid = panel["health_valid"][:, 2:4].reshape(-1).bool()
    dh = health[:, 2:4].reshape(-1)
    drop = hvalid & (dh < 0)
    extra["hud_during_negative_health_outcome"] = (pos >= 63) & drop[:, None]
    extra["hud_without_health_drop"] = (pos >= 63) & (hvalid & (dh == 0))[:, None]
    actions = panel["actions"][:, 1:3].reshape(-1)
    extra["sleep_action_all_tokens"] = (actions == 6)[:, None].expand(-1, P)
    if "asleep" in panel:
        proxy = panel["asleep"].bool()
        onset = (~proxy[:, 1:3] & proxy[:, 2:4]).reshape(-1)
        extra["sleep_render_proxy_onset_all_tokens"] = onset[:, None].expand(-1, P)
    coverage = {
        "windows": b, "layout_valid_frames": int(valid.sum()),
        "all_four_layouts_valid_windows": int(valid.all(1).sum()),
        "two_scored_transitions": n, "exact_layout_transition_pairs": int(known.sum()),
        "unknown_layout_transition_pairs": int((~known).sum()),
        "negative_health_outcome_transitions": int(drop.sum()),
        "health_outcome_labels_are_not_attack_attribution": True,
        "attack_readiness": "unavailable", "sleep_initiation": "image-signature proxy only",
        "action_counts": {str(a): int((actions == a).sum()) for a in range(17)},
        "category_partition_counts": {k: int(v.sum()) for k, v in partition.items()},
        "extra_overlapping_stratum_counts": {k: int(v.sum()) for k, v in extra.items()},
        "mob_change_semantics": "screen-cell change; camera displacement and individual mob motion are not separated",
    }
    return partition, {**partition, **extra}, coverage


def stat_accumulator():
    return {"cells": 0, "mse_sum": 0., "copy_mse_sum": 0., "margin_sum": 0.,
            "router_entropy_sum": 0., "router_agreement": 0, "router_best_probability_sum": 0.,
            "router_ce_sum": 0., "between_head_mse_sum": 0., "selected_output_gradient_sq_sum": 0.,
            "winner_counts": torch.zeros(K, dtype=torch.long),
            "selected_output_gradient_sq_by_head": torch.zeros(K, dtype=torch.float64)}


def add_stats(acc, mask, err, best, pi, ce, copy_err, cand, target, full_cell_count):
    count = int(mask.sum())
    if not count:
        return
    best_err = err.gather(-1, best[..., None])[..., 0]
    top = err.topk(2, dim=-1, largest=False).values
    entropy = -(pi * pi.clamp_min(1e-30).log()).sum(-1)
    chosen = cand.gather(2, best[..., None, None].expand(-1, -1, 1, D))[:, :, 0]
    output_grad_sq = (2 * (chosen - target) / (D * full_cell_count)).double().square().sum(-1)
    pairwise = torch.stack([(cand[:, :, j] - cand[:, :, k]).square().mean(-1)
                            for j in range(K) for k in range(j)]).mean(0)
    acc["cells"] += count
    for key, value in (("mse_sum", best_err), ("copy_mse_sum", copy_err),
                       ("margin_sum", top[..., 1] - top[..., 0]), ("router_entropy_sum", entropy),
                       ("router_best_probability_sum", pi.gather(-1, best[..., None])[..., 0]),
                       ("router_ce_sum", ce), ("between_head_mse_sum", pairwise),
                       ("selected_output_gradient_sq_sum", output_grad_sq)):
        acc[key] += float(value[mask].sum())
    acc["router_agreement"] += int((pi.argmax(-1)[mask] == best[mask]).sum())
    acc["winner_counts"] += torch.bincount(best[mask], minlength=K)
    acc["selected_output_gradient_sq_by_head"].scatter_add_(0, best[mask], output_grad_sq[mask])


def finish_stats(acc, total_cells, patch_loss):
    n = acc["cells"]
    q = acc["winner_counts"].double() / max(n, 1)
    entropy = float(-(q[q > 0] * q[q > 0].log()).sum())
    return {"cells": n, "cell_fraction": n / total_cells,
            "mean_min_K_mse": acc["mse_sum"] / n if n else None,
            "globally_normalized_patch_loss": acc["mse_sum"] / total_cells,
            "patch_loss_fraction": acc["mse_sum"] / (patch_loss * total_cells) if patch_loss else None,
            "mean_copy_mse": acc["copy_mse_sum"] / n if n else None,
            "mean_runnerup_margin": acc["margin_sum"] / n if n else None,
            "winner_counts": acc["winner_counts"].tolist(), "winner_entropy_nats": entropy,
            "winner_entropy_fraction_log_K": entropy / math.log(K) if n else None,
            "mean_router_entropy_nats": acc["router_entropy_sum"] / n if n else None,
            "router_argmax_agreement": acc["router_agreement"] / n if n else None,
            "mean_router_probability_of_winner": acc["router_best_probability_sum"] / n if n else None,
            "mean_router_ce": acc["router_ce_sum"] / n if n else None,
            "mean_between_head_mse": acc["between_head_mse_sum"] / n if n else None,
            "selected_candidate_output_cotangent_norm": math.sqrt(acc["selected_output_gradient_sq_sum"]),
            "selected_candidate_output_cotangent_norm_by_head": acc["selected_output_gradient_sq_by_head"].sqrt().tolist()}


def predictor_paths(z, actions, model, strata, microbatch):
    b = len(z)
    full_cells = b * 2 * P
    leaf = z.detach().requires_grad_(True)
    params = list(model.parameters())
    size = sum(p.numel() for p in params)
    gz = {name: torch.zeros_like(leaf) for name in MAIN_TERMS[:3]}
    gz["mse_mob_related"] = torch.zeros_like(leaf)
    gp = {name: torch.zeros(size) for name in ("mse_input", "router_weighted", "mse_mob_related")}
    stats = {name: stat_accumulator() for name in ("all", *strata)}
    losses = {"patch_mse": 0., "router_ce_unweighted": 0.}
    checks = []
    for start in range(0, b, microbatch):
        stop = min(b, start + microbatch)
        prev = leaf[start:stop, 0:2].flatten(0, 1)
        cur = leaf[start:stop, 1:3].flatten(0, 1)
        target = leaf[start:stop, 2:4].flatten(0, 1)
        cand, router = model(prev, cur, actions[start:stop, 1:3].flatten(0, 1))
        err = (cand - target[:, :, None]).square().mean(-1)
        best = err.argmin(-1)
        ce = F.cross_entropy(router.flatten(0, 1), best.flatten(), reduction="none").view(best.shape)
        out_err = (cand - target.detach()[:, :, None]).square().mean(-1)
        target_err = (cand.detach() - target[:, :, None]).square().mean(-1)
        selected = lambda e: e.gather(-1, best[..., None])[..., 0]
        mse = selected(err).sum() / full_cells
        lout = selected(out_err).sum() / full_cells
        ltgt = selected(target_err).sum() / full_cells
        lrouter = ROUTER_WEIGHT * ce.sum() / full_cells
        mobmask = strata["mob_related"][2 * start:2 * stop]
        lmob = (selected(err) * mobmask).sum() / full_cells
        outputs = {}
        for name, loss in (("mse_input", lout), ("mse_target", ltgt),
                           ("router_weighted", lrouter), ("mse_mob_related", lmob)):
            requested = [leaf] if name == "mse_target" else [leaf, *params]
            gradients = torch.autograd.grad(loss, requested, retain_graph=True, allow_unused=True)
            outputs[name] = gradients[0].detach()
            gz[name] += outputs[name]
            if name != "mse_target":
                gp[name] += flatten_grads(gradients[1:], params)
        if start == 0:
            direct = torch.autograd.grad(mse + lrouter, [leaf, *params], retain_graph=True, allow_unused=True)
            joined = outputs["mse_input"] + outputs["mse_target"] + outputs["router_weighted"]
            check = {"window_start": start, "window_count": stop - start,
                     "mse_scalar_paths_each_equal_original": max(abs(float(mse.detach() - lout.detach())), abs(float(mse.detach() - ltgt.detach()))),
                     "leaf_gradient_relative_error": relative_error(direct[0].detach(), joined),
                     "predictor_gradient_relative_error": relative_error(flatten_grads(direct[1:], params), gp["mse_input"] + gp["router_weighted"])}
            assert check["leaf_gradient_relative_error"] < 2e-4, check
            assert check["predictor_gradient_relative_error"] < 2e-4, check
            checks.append(check)
        with torch.no_grad():
            losses["patch_mse"] += float(mse)
            losses["router_ce_unweighted"] += float(ce.sum() / full_cells)
            pi = router.softmax(-1)
            copy_err = (cur - target).square().mean(-1)
            for name in stats:
                mask = torch.ones_like(best, dtype=torch.bool) if name == "all" else strata[name][2 * start:2 * stop]
                add_stats(stats[name], mask, err, best, pi, ce, copy_err, cand, target, full_cells)
        del cand, router, outputs, err, out_err, target_err, mse, lout, ltgt, lrouter, lmob, ce
        print(f"predictor windows {stop}/{b}", flush=True)
    return gz, gp, {name: finish_stats(acc, full_cells, losses["patch_mse"]) for name, acc in stats.items()}, losses, checks


def run_step(panel, step, checkpoint_path, args, pick, directions, panel_hash):
    started = time.time()
    ck = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    assert ck["arm"] == "mop_sig" and int(ck["update"]) == step
    cfg = load_recipe(ROOT / "d4mj/recipes/lewm_mamba_raw.json")
    projector = LeWMProjector(D, cfg.encoder).float().train()
    projector.load_state_dict(ck["patch_proj"])
    predictor = PatchPredictor(K).float().train()
    predictor.load_state_dict(ck["predictor"])
    source_bn_before = {k: v.detach().clone() for k, v in projector.state_dict().items() if "running_" in k or "num_batches" in k}
    tokens = panel["tokens"].get(step, panel["tokens"].get(str(step)))
    assert tokens.shape == (128, 4, P, D)
    h = tokens.detach().float().clone().requires_grad_(True)
    z = projector(h.reshape(-1, D)).view_as(h)
    partition, strata, coverage = masks_for_panel(panel, len(h))
    gz, pred_grads, stats, losses, checks = predictor_paths(z, panel["actions"].long(), predictor, strata, args.microbatch)

    values = z.detach().permute(1, 0, 2, 3).reshape(4, -1, D)[:, pick]
    sig_scalar, sig_gradient = chunked_sigreg(values, directions, args.direction_chunk)
    sig_flat = torch.zeros(4, len(h) * P, D)
    sig_flat[:, pick] = sig_gradient * SIG_WEIGHT
    gz["sigreg_weighted"] = sig_flat.view(4, len(h), P, D).permute(1, 0, 2, 3).contiguous()
    losses["patch_sigreg_unweighted"] = sig_scalar
    losses["patch_sigreg_weighted"] = sig_scalar * SIG_WEIGHT
    losses["patch_plus_router_plus_sigreg"] = losses["patch_mse"] + ROUTER_WEIGHT * losses["router_ce_unweighted"] + SIG_WEIGHT * sig_scalar

    params = list(projector.parameters())
    proj_grads, preprojector = {}, {}
    total_gz = sum(gz[n] for n in MAIN_TERMS)
    for name in (*MAIN_TERMS, "mse_mob_related", "direct_total"):
        cotangent = total_gz if name == "direct_total" else gz[name]
        g = torch.autograd.grad(z, [*params, h], grad_outputs=cotangent, retain_graph=name != "direct_total")
        proj_grads[name] = flatten_grads(g[:-1], params)
        preprojector[name] = leaf_report(g[-1].detach())
    joined = sum(proj_grads[n] for n in MAIN_TERMS)
    proj_check = relative_error(proj_grads["direct_total"], joined)
    assert proj_check < 3e-4, proj_check
    proj_grads["mse_complement"] = proj_grads["mse_input"] + proj_grads["mse_target"] - proj_grads["mse_mob_related"]
    gz["mse_complement"] = gz["mse_input"] + gz["mse_target"] - gz["mse_mob_related"]

    pred_named = list(predictor.named_parameters())
    offsets, pos = {}, 0
    for name, p in pred_named:
        offsets[name] = (pos, pos + p.numel(), list(p.shape))
        pos += p.numel()
    selected_head_parameter_norms = {}
    for term, vector in pred_grads.items():
        selected_head_parameter_norms[term] = {}
        for name in ("out.weight", "out.bias", "router.weight", "router.bias"):
            lo, hi, shape = offsets[name]
            block = vector[lo:hi].view(shape)
            pieces = block.reshape(K, D, -1) if name.startswith("out.") else block.reshape(K, -1)
            selected_head_parameter_norms[term][name] = [float(x.double().norm()) for x in pieces]

    report = {
        "step": step, "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha(checkpoint_path),
        "panel_sha256": panel_hash, "CPU_FP32": True, "threads": torch.get_num_threads(),
        "cohort": {"windows": len(h), "frames": len(h) * 4, "BN_patch_rows": len(h) * 4 * P,
                   "private_BN_mode": "train, one whole-cohort projector call", "predictor_microbatch_windows": args.microbatch},
        "label_coverage": coverage, "losses": losses, "head_and_event_statistics": stats,
        "projected_state_cotangents": {k: leaf_report(v) for k, v in gz.items()},
        "preprojector_backbone_output_cotangents": preprojector,
        "projector_parameter_gradients": vector_report({k: v for k, v in proj_grads.items() if k != "direct_total"}),
        "predictor_parameter_gradients": vector_report(pred_grads, ("mse_input", "router_weighted")),
        "predictor_head_parameter_gradient_norms": selected_head_parameter_norms,
        "checks": {"first_microbatch_direct_objective": checks,
                   "whole_projector_gradient_sum_relative_error": proj_check,
                   "label_partition_cells": sum(int(m.sum()) for m in partition.values()),
                   "expected_label_partition_cells": len(h) * 2 * P,
                   "private_BN_num_batches_delta": int(projector[1].num_batches_tracked - source_bn_before["1.num_batches_tracked"]),
                   "no_optimizer_created_or_stepped": True},
        "randomness": {"pick_seed": args.seed, "directions_seed": args.seed + 1,
                       "pick_sha256": tensor_sha(pick), "directions_sha256": tensor_sha(directions),
                       "directions": SIG_PROJ, "knots": SIG_KNOTS, "patches_each_frame_index": SIG_N,
                       "directions_chunk": args.direction_chunk, "historical_projection_RNG_recovered": False},
        "limits": ["Checkpoint-local FP32 assay, not historical bf16 optimizer replay.",
                   "Parameter gradients cover projector/predictor, not ViT parameters or CLS-versus-patch competition.",
                   "Main four terms partition gradients; output-only and target-only MSE scalar values must not be added.",
                   "mse_mob_related/complement are an overlapping second partition of MSE only, including input and target paths.",
                   "Mob-related loss sources require exact current and target layout coverage; unknown labels stay in complement.",
                   "Loss-source labels are distinct from where cotangents land through attention and BN.",
                   "Head imbalance or local gradient conflict does not prove a training mechanism or a repair."],
        "elapsed_seconds": time.time() - started,
        "sources_sha256": {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(), HERE / "PROTOCOL.md", SE_SOURCE, LEWM_SOURCE)},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"projector_parameter_gradients": proj_grads, "predictor_parameter_gradients": pred_grads,
                "predictor_parameter_slices": offsets,
                "projector_parameter_names_shapes": [(n, list(p.shape)) for n, p in projector.named_parameters()],
                "per_state_row_cotangent_norms": {k: v.norm(dim=-1) for k, v in gz.items()},
                "pick": pick, "directions": directions}, OUT / f"objective_{step}_gradients.pt")
    (OUT / f"objective_{step}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"step": step, "losses": losses, "projector_sum_check": proj_check,
                      "seconds": report["elapsed_seconds"]}), flush=True)


def self_test():
    torch.manual_seed(1217)
    values = torch.randn(4, 8, 7, requires_grad=True)
    dr = torch.randn(7, SIG_PROJ)
    dr /= dr.norm(dim=0, keepdim=True)
    full = SIGReg(SIG_KNOTS, SIG_PROJ)(values, directions=dr)
    gfull = torch.autograd.grad(full, values)[0]
    scalar, grad = chunked_sigreg(values, dr, 64)
    sig_value_error = abs(float(full.detach()) - scalar)
    assert sig_value_error < 2e-5
    assert relative_error(gfull, grad) < 2e-5
    # A small non-diagonal BN/projector toy checks shared input/target paths.
    h = torch.randn(3, 4, 2, 3, requires_grad=True)
    phi = nn.Sequential(nn.Linear(3, 5), nn.BatchNorm1d(5), nn.GELU(), nn.Linear(5, 3)).train()
    z = phi(h.reshape(-1, 3)).view_as(h)
    cand = z[:, 0:2] * .2 + z[:, 1:3] * .5
    target = z[:, 2:4]
    full = (cand - target).square().mean()
    out = (cand - target.detach()).square().mean()
    tgt = (cand.detach() - target).square().mean()
    pp = list(phi.parameters())
    direct = flatten_grads(torch.autograd.grad(full, pp, retain_graph=True), pp)
    go = flatten_grads(torch.autograd.grad(out, pp, retain_graph=True), pp)
    gt = flatten_grads(torch.autograd.grad(tgt, pp), pp)
    assert relative_error(direct, go + gt) < 2e-5
    print(json.dumps({"self_test": "passed", "SIGReg_chunk_value_error": sig_value_error,
                      "SIGReg_chunk_gradient_relative_error": relative_error(gfull, grad),
                      "shared_BN_gradient_path_relative_error": relative_error(direct, go + gt)}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel", type=Path, default=OUT / "objective_panel.pt")
    ap.add_argument("--steps", default="1000,2000,4000,10000")
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--direction-chunk", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026101701)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    assert 1 <= args.microbatch <= 128 and 1 <= args.direction_chunk <= SIG_PROJ
    if not args.panel.exists():
        raise SystemExit(f"Waiting for fixed objective panel: {args.panel}")
    panel = torch.load(args.panel, map_location="cpu", mmap=True, weights_only=False)
    pick = torch.randperm(128 * P, generator=torch.Generator().manual_seed(args.seed))[:SIG_N]
    directions = torch.randn(D, SIG_PROJ, generator=torch.Generator().manual_seed(args.seed + 1))
    directions /= directions.norm(dim=0, keepdim=True)
    panel_hash = sha(args.panel)
    for step in [int(x) for x in args.steps.split(",")]:
        path = panel["checkpoint_paths"].get(step, panel["checkpoint_paths"].get(str(step)))
        assert path is not None, step
        run_step(panel, step, Path(path), args, pick, directions, panel_hash)


if __name__ == "__main__":
    main()
