"""Existing-vector summaries and a narrowly specified SIGReg direction sensitivity.

Primary objective outputs are never overwritten. The optional sensitivity holds
the original 512 patch picks, cohort and checkpoint fixed, changes only the 1024
directions, and runs only the private projector/SIGReg. No predictor or ViT pass.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import objective_cpu as O


def groups(meta):
    slices, offset = {}, 0
    for name, shape in meta:
        n = math.prod(shape)
        slices[name] = torch.arange(offset, offset + n)
        offset += n
    return {**slices, "Linear0_all": torch.cat([slices["0.weight"], slices["0.bias"]]),
            "BN_affine_all": torch.cat([slices["1.weight"], slices["1.bias"]]),
            "Linear3_all": torch.cat([slices["3.weight"], slices["3.bias"]])}


def group_report(terms, meta):
    full_sig_sq = float(terms["sigreg_weighted"].double().square().sum())
    out = {}
    for name, idx in groups(meta).items():
        g = {n: terms[n][idx] for n in O.MAIN_TERMS}
        report = O.vector_report(g)
        mse = g["mse_input"] + g["mse_target"]
        sig = g["sigreg_weighted"]
        mn, sn = float(mse.double().norm()), float(sig.double().norm())
        report.update({"SIGReg_norm_over_combined_MSE": sn / mn if mn else None,
                       "SIGReg_squared_norm_fraction_of_global_SIGReg": sn * sn / full_sig_sq if full_sig_sq else None,
                       "near_zero_group_do_not_interpret_projection": report["total_norm"] < 1e-7})
        out[name] = report
    return out


def existing():
    rows, layers, preprojector = [], {}, {}
    for step in (1000, 2000, 4000, 10000):
        d = json.loads((O.OUT / f"objective_{step}.json").read_text())
        raw = torch.load(O.OUT / f"objective_{step}_gradients.pt", map_location="cpu", mmap=True, weights_only=False)
        stats = d["head_and_event_statistics"]
        pg = d["projector_parameter_gradients"]
        known_cells = stats["mob_related"]["cells"] + stats["other_known_map"]["cells"]
        known_loss = stats["mob_related"]["globally_normalized_patch_loss"] + stats["other_known_map"]["globally_normalized_patch_loss"]
        rows.append({
            "step": step, "patch_MSE": d["losses"]["patch_mse"],
            "known_mob_related_mean_MSE": stats["mob_related"]["mean_min_K_mse"],
            "known_mob_related_copy_MSE": stats["mob_related"]["mean_copy_mse"],
            "known_other_map_mean_MSE": stats["other_known_map"]["mean_min_K_mse"],
            "known_mob_MSE_over_other_known_map": stats["mob_related"]["mean_min_K_mse"] / stats["other_known_map"]["mean_min_K_mse"],
            "mob_related_fraction_of_exactly_covered_ordinary_map_cells": stats["mob_related"]["cells"] / known_cells,
            "mob_related_fraction_of_exactly_covered_ordinary_map_MSE": stats["mob_related"]["globally_normalized_patch_loss"] / known_loss,
            "known_mob_related_fraction_of_whole_panel_MSE": stats["mob_related"]["patch_loss_fraction"],
            "hard_winners": {k: {"counts": stats[k]["winner_counts"], "cells": stats[k]["cells"],
                                  "frequencies": [x / max(stats[k]["cells"], 1) for x in stats[k]["winner_counts"]],
                                  "entropy_fraction_log4": stats[k]["winner_entropy_fraction_log_K"],
                                  "router_argmax_agreement": stats[k]["router_argmax_agreement"]}
                             for k in ("all", "mob_related", "zombie_target", "hud")},
            "projector_target_to_input_MSE_gradient_norm": pg["terms"]["mse_target"]["norm"] / pg["terms"]["mse_input"]["norm"],
            "projector_target_input_MSE_cosine": pg["cosines"]["mse_input"]["mse_target"],
            "projector_additive_projection": {k: pg["terms"][k]["additive_projection_on_total"] for k in O.MAIN_TERMS},
            "sleep_render_proxy_onset": {k: stats["sleep_render_proxy_onset_all_tokens"][k]
                                         for k in ("cells", "cell_fraction", "mean_min_K_mse", "patch_loss_fraction")},
        })
        layers[str(step)] = group_report(raw["projector_parameter_gradients"], raw["projector_parameter_names_shapes"])
        n = {k: v["norm"] for k, v in d["preprojector_backbone_output_cotangents"].items()}
        preprojector[str(step)] = {
            "norms": n, "SIGReg_over_MSE_input_norm": n["sigreg_weighted"] / n["mse_input"],
            "SIGReg_over_MSE_target_norm": n["sigreg_weighted"] / n["mse_target"],
            "SIGReg_over_combined_MSE_norm_lower_bound": n["sigreg_weighted"] / (n["mse_input"] + n["mse_target"]),
            "note": "Combined-MSE norm and cotangent cosines were not saved. Lower bound follows the triangle inequality. These are encoder-output cotangents, not ViT parameter gradients.",
        }
    wanted = {1000, 2000, 4000, 10000}
    logs = []
    logpath = O.ROOT / "artifacts/eda/spatial_encoder_v1/stage2_mop_sig_s1/metrics.jsonl"
    for line in logpath.read_text().splitlines():
        x = json.loads(line)
        if int(x["update"]) not in wanted:
            continue
        cls = x["cls_pred"] + 0.09 * x["cls_reg"]
        patch = x["patch_pred"] + 0.1 * x["router_ce"] + O.SIG_WEIGHT * x["ac"]
        logs.append({"update": x["update"], "logged_total_loss": x["loss"],
                     "CLS_prediction": x["cls_pred"], "weighted_CLS_SIGReg": .09 * x["cls_reg"],
                     "CLS_path_sum": cls, "patch_MSE": x["patch_pred"],
                     "weighted_router_CE": .1 * x["router_ce"], "weighted_patch_SIGReg": O.SIG_WEIGHT * x["ac"],
                     "patch_path_sum": patch, "sum_rounded_terms_minus_logged_total": cls + patch - x["loss"],
                     "logged_full_model_gradient_norm": x["grad_norm"],
                     "note": "Actual historical scalar log, a different batch/direction draw from the fixed assay; existing global clipping audit is not rerun."})
    return {"compact_checkpoint_rows": rows, "projector_parameter_groups": layers,
            "preprojector_output_cotangent_norm_ratios": preprojector,
            "existing_training_scalar_context": logs, "training_log_sha256": O.sha(logpath)}


def sensitivity(step, direction_seed):
    panel_path = O.OUT / "objective_panel.pt"
    panel = torch.load(panel_path, map_location="cpu", mmap=True, weights_only=False)
    old = torch.load(O.OUT / f"objective_{step}_gradients.pt", map_location="cpu", mmap=True, weights_only=False)
    primary = json.loads((O.OUT / f"objective_{step}.json").read_text())
    path = Path(panel["checkpoint_paths"][step])
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    cfg = O.load_recipe(O.ROOT / "d4mj/recipes/lewm_mamba_raw.json")
    phi = O.LeWMProjector(O.D, cfg.encoder).float().train()
    phi.load_state_dict(ck["patch_proj"])
    h = panel["tokens"][step].detach().float().clone().requires_grad_(True)
    z = phi(h.reshape(-1, O.D)).view_as(h)
    pick = old["pick"].clone()
    assert O.tensor_sha(pick) == primary["randomness"]["pick_sha256"]
    directions = torch.randn(O.D, O.SIG_PROJ, generator=torch.Generator().manual_seed(direction_seed))
    directions /= directions.norm(dim=0, keepdim=True)
    values = z.detach().permute(1, 0, 2, 3).reshape(4, -1, O.D)[:, pick]
    scalar, gradient = O.chunked_sigreg(values, directions, 64)
    flat = torch.zeros(4, len(h) * O.P, O.D)
    flat[:, pick] = O.SIG_WEIGHT * gradient
    gz = flat.view(4, len(h), O.P, O.D).permute(1, 0, 2, 3).contiguous()
    params = list(phi.parameters())
    grads = torch.autograd.grad(z, [*params, h], grad_outputs=gz)
    gp = O.flatten_grads(grads[:-1], params)
    terms = {n: old["projector_parameter_gradients"][n].clone() for n in O.MAIN_TERMS}
    terms["sigreg_weighted"] = gp
    primary_sig = old["projector_parameter_gradients"]["sigreg_weighted"]
    result = {
        "step": step, "only_changed": "independent SIGReg directions; original patch picks unchanged",
        "directions_seed": direction_seed, "directions_sha256": O.tensor_sha(directions),
        "pick_sha256": O.tensor_sha(pick), "weighted_SIGReg_loss": scalar * O.SIG_WEIGHT,
        "projector_parameter_gradients": O.vector_report(terms),
        "projector_parameter_groups": group_report(terms, old["projector_parameter_names_shapes"]),
        "primary_vs_second_SIGReg_gradient_cosine": float(torch.dot(primary_sig.double(), gp.double()) / (primary_sig.double().norm() * gp.double().norm())),
        "preprojector_SIGReg_cotangent_norm": float(grads[-1].double().norm()),
        "scope": "Same single cohort and FP32 private train-BN projector; only direction sensitivity, no independent-data or training-seed replication.",
    }
    torch.save({"projector_SIGReg_gradient": gp, "directions": directions, "pick": pick},
               O.OUT / f"objective_SIGReg_sensitivity_{step}.pt")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--direction-seed", type=int, default=2026101703)
    args = ap.parse_args()
    result = existing()
    if args.sensitivity:
        result["independent_direction_sensitivity"] = {str(s): sensitivity(s, args.direction_seed) for s in (1000, 4000)}
    result["limits"] = [
        "Raw parameter-gradient projections are not AdamW update shares or ViT parameter gradients.",
        "Near-zero pre-BN linear-bias gradients are cancellation noise; their projections are not interpretable.",
        "Only36windows/72scored transitions have exact layouts; covered-mob loss is not global mob prevalence.",
        "Health-event mask covers all18HUD tokens during two negative-health outcomes, not specifically token63; cannot infer that the health icon itself is ignored.",
        "Sleep rendering signature onset, SLEEP action and exact zombie attack readiness are distinct; readiness is unavailable.",
        "Local loss/gradient allocation and noncollapsed global head use do not establish semantic modes or the cause of learned erasure.",
    ]
    result["sources_sha256"] = {str(p.relative_to(O.ROOT)): O.sha(p) for p in (Path(__file__).resolve(), Path(O.__file__).resolve(), O.HERE / "PROTOCOL.md")}
    (O.OUT / "objective_followup.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(O.OUT / "objective_followup.json"),
                      "sensitivity_steps": list(result.get("independent_direction_sensitivity", {}))}, indent=2))


if __name__ == "__main__":
    main()
