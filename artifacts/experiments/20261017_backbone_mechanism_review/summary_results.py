"""Summarize the eight corrected Part-B JSONs without importing torch or weights.

Default: write summary.json and SUMMARY.md beside the production result JSONs.
Smoke files are never counted. --self-test uses only generated temporary JSONs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import tempfile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "artifacts/eda/backbone_mechanism_v2"
DEFAULT_PART_A = ROOT / "artifacts/eda/backbone_mechanism_v1/repr.json"
SEEDS = (1, 2)
STEPS = (1000, 2000, 4000, 10000)
TERMS = ("cls_pred", "cls_sigreg", "patch_mse_input", "patch_mse_target", "router_ce", "patch_sigreg")
PRIMARY = ("A1", "A3", "probe")
SECONDARY = ("A1_mob", "A3_full_nonplayer")
GROUPS = ("all_backbone", "patch_pos_cls_embeddings", "blocks_1-4", "blocks_5-8", "blocks_9-12", "final_norm")
VARIANTS = ("raw", "saved_second_moment_preconditioned")
PIN_SUFFIXES = ("part_b_v2.py", "metric_cpu.py", "CORRECTED_PART_B_PROTOCOL.md", "train_batches.pt", "panel.pt", "regularizer_draws.pt")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    def bad_constant(value):
        raise ValueError("nonfinite JSON number: " + value)
    return json.loads(Path(path).read_text(), parse_constant=bad_constant)


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(result, seed, step):
    require(result["seed"] == seed and result["step"] == step, "seed/step mismatch")
    require(result["CPU_FP32"] is True and result["Mamba_backend"] == "reference", "unexpected numerical backend")
    require(result["train_batches"] == 4, "production result must contain all four B128 TRAIN cohorts")
    require(result["parameter_selection"] == "encoder.backbone ONLY; CLS projector excluded", "unexpected parameter selection")
    require(len(result["checks"]) == 4, "expected four cohort mechanical-check records")
    for check in result["checks"]:
        require(check["BN_num_batches_delta"] == [1, 1, 1] and check["BN_reset_to_checkpoint_before_cohort"] is True, "BN population/reset check failed")
        for key in ("mse_path_gradient_sum_relative_error", "ViT_first_micro_gradient_sum_relative_error"):
            require(finite(check[key]) and 0 <= check[key] < 2e-5, "failed cohort operator check: " + key)
    error = result["metric_VJP_check"]["ViT_first_micro_gradient_sum_relative_error"]
    require(finite(error) and 0 <= error < 2e-5, "metric VJP operator check failed")
    pins = result["sources_sha256"]
    for suffix in PIN_SUFFIXES:
        require(sum(Path(p).name == suffix for p in pins) == 1, "missing/ambiguous pin: " + suffix)
    require(all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in pins.values()), "malformed source hash")
    for variant, cohort_key in (("raw", "per_cohort_raw"), ("saved_second_moment_preconditioned", "per_cohort_preconditioned")):
        reports = [result[variant], *result[cohort_key]]
        require(len(reports) == 5, "expected mean and four per-cohort gradient reports")
        for report in reports:
            require(set(report["terms"]) == set(TERMS), "unexpected gradient terms")
            require(set(report["groups"]) == set(GROUPS[1:]), "unexpected ViT parameter groups")
            require(finite(report["total_norm"]) and report["total_norm"] > 0, "invalid gradient norm")
            shares = [report["terms"][t]["additive_projection"] for t in TERMS]
            require(all(finite(v) for v in shares) and math.isclose(sum(shares), 1, abs_tol=1e-5), "global projection shares do not sum to one")
            for group in report["groups"].values():
                gs = [group["additive_projection"][t] for t in TERMS]
                require(all(v is None for v in gs) or (all(finite(v) for v in gs) and math.isclose(sum(gs), 1, abs_tol=1e-5)), "group projection shares invalid")
    for key in ("raw_gradient_cross_batch_coherence", "preconditioned_gradient_cross_batch_coherence"):
        require(set(result[key]) == set(TERMS), "unexpected coherence terms")
        require(all(finite(v) and 0 <= v <= 1 + 1e-6 for v in result[key].values()), "invalid cross-cohort coherence")
    effects = result["first_order_effects"]
    require(set(PRIMARY) <= set(effects), "missing primary metric")
    require(set(effects) <= set(PRIMARY + SECONDARY), "unknown metric; amend summary deliberately")
    for metric, record in effects.items():
        for field in ("effect_per_term", "numerical_sign_tolerance", "resolved_harmful", "resolved_helpful", "per_TRAIN_batch_effects", "per_batch_resolved_harmful_counts"):
            require(set(record[field]) == set(TERMS), metric + ": unexpected/missing terms in " + field)
        for term in TERMS:
            effect, tol = record["effect_per_term"][term], record["numerical_sign_tolerance"][term]
            require(finite(effect) and finite(tol) and tol >= 0, metric + ": invalid effect/sign tolerance")
            require(record["resolved_harmful"][term] is (effect > tol), metric + ": harmful flag conflicts with numerical guard")
            require(record["resolved_helpful"][term] is (effect < -tol), metric + ": helpful flag conflicts with numerical guard")
            values = record["per_TRAIN_batch_effects"][term]
            require(len(values) == 4 and all(finite(v) for v in values), metric + ": expected four finite cohort effects")
            require(math.isclose(statistics.mean(values), effect, rel_tol=1e-6, abs_tol=1e-12), metric + ": mean conflicts with cohort effects")
            count = record["per_batch_resolved_harmful_counts"][term]
            require(isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 4, "invalid resolved harmful cohort count")
        cr = record["cancellation_ratio"]
        require(cr is None or (finite(cr) and 0 <= cr <= 1 + 1e-6), "invalid effect cancellation ratio")
    return result


def part_a_condition(path):
    data = read_json(path)
    metrics = {}
    for name, key in (("A1", "A1_transport_ratio"), ("A3", "A3_position_share")):
        raw, mop = data["raw"][key], data["mop_s1@10000"][key]
        low, high = data["mop_s1@10000_minus_raw"][name]
        difference = mop - raw
        relative = abs(difference) / abs(raw) if raw else None
        excludes_zero = low > 0 or high < 0
        material = excludes_zero and relative is not None and relative >= .10
        metrics[name] = dict(raw=raw, mop_s1_10000=mop, difference=difference,
                             absolute_difference_over_abs_raw=relative, paired_interval=[low, high],
                             interval_excludes_zero=excludes_zero, material_difference=material,
                             materially_worse=material and difference > 0)
    return dict(source=str(path), sha256=sha(path), roots=data.get("roots"), episodes=data.get("episodes"),
                criterion="paired interval excludes zero AND absolute point difference >= 10% of Raw; worse requires positive difference",
                metrics=metrics,
                original_negative_part_A_condition=all(not v["material_difference"] for v in metrics.values()),
                concrete_suspicion_part_A_condition=any(v["materially_worse"] for v in metrics.values()))


def checkpoint_detail(result):
    effects = {}
    for metric, record in result["first_order_effects"].items():
        terms = {}
        for term in TERMS:
            values = record["per_TRAIN_batch_effects"][term]
            terms[term] = dict(effect=record["effect_per_term"][term], numerical_sign_tolerance=record["numerical_sign_tolerance"][term],
                               resolved_harmful=record["resolved_harmful"][term], resolved_helpful=record["resolved_helpful"][term],
                               per_TRAIN_batch_effects=values, positive_batch_count=sum(v > 0 for v in values),
                               negative_batch_count=sum(v < 0 for v in values), zero_batch_count=sum(v == 0 for v in values),
                               resolved_harmful_batch_count=record["per_batch_resolved_harmful_counts"][term],
                               resolved_helpful_batch_count=None, batch_effect_min=min(values), batch_effect_max=max(values),
                               batch_effect_population_sd=statistics.pstdev(values),
                               note="Per-batch helpful tolerances are not exported; do not infer resolved helpful counts from raw signs.")
        effects[metric] = dict(value=record.get("value"), cancellation_ratio=record["cancellation_ratio"], terms=terms)
    return dict(seed=result["seed"], step=result["step"], first_order_effects=effects,
                raw_gradient_cross_batch_coherence=result["raw_gradient_cross_batch_coherence"],
                preconditioned_gradient_cross_batch_coherence=result["preconditioned_gradient_cross_batch_coherence"],
                checks=result.get("checks"), metric_VJP_check=result.get("metric_VJP_check"),
                metric_parts=result.get("metric_parts"), loss_scalars=result.get("loss_scalars"),
                parameter_selection=result["parameter_selection"], parameter_count=result.get("parameter_count"),
                CPU_FP32=result["CPU_FP32"], Mamba_backend=result["Mamba_backend"],
                checkpoint=result.get("checkpoint"), checkpoint_sha256_reported=result.get("checkpoint_sha256"))


def collect_pins(results, verify_current=True):
    reported = {}
    for tag, result in results.items():
        for path, digest in result["sources_sha256"].items():
            reported.setdefault(path, {}).setdefault(digest, []).append(tag)
    conflicts = {p: v for p, v in reported.items() if len(v) > 1}
    verified, mismatches = {}, {}
    if verify_current:
        for path, values in reported.items():
            if Path(path).suffix not in (".py", ".md"):
                continue
            actual = Path(path) if Path(path).is_absolute() else ROOT / path
            digest = sha(actual) if actual.is_file() else None
            verified[path] = digest
            if digest not in values or len(values) != 1:
                mismatches[path] = dict(current_sha256=digest, reported=values)
    return dict(reported=reported, conflicting_pins=conflicts, current_text_source_sha256=verified,
                current_text_source_mismatches=mismatches, consistent=not conflicts and not mismatches,
                binary_artifact_pins="Reported hashes are compared across results; no checkpoint or tensor file is loaded or rehashed.")


def sign_counts(results, complete):
    report = {}
    for metric in PRIMARY + SECONDARY:
        report[metric] = {}
        for term in TERMS:
            by_seed = {}
            for seed in SEEDS:
                present = [(step, results[f"s{seed}_{step}"]["first_order_effects"].get(metric))
                           for step in STEPS if f"s{seed}_{step}" in results]
                helpful = [step for step, r in present if r is not None and r["resolved_helpful"][term]]
                harmful = [step for step, r in present if r is not None and r["resolved_harmful"][term]]
                unresolved = [step for step, r in present if r is not None and not r["resolved_harmful"][term] and not r["resolved_helpful"][term]]
                missing = [step for step in STEPS if step not in [s for s, r in present if r is not None]]
                by_seed[str(seed)] = dict(resolved_harmful_steps=harmful, resolved_harmful_count=len(harmful),
                                         resolved_helpful_steps=helpful, resolved_helpful_count=len(helpful),
                                         unresolved_steps=unresolved, missing_steps=missing)
            paired_harmful = sorted(set(by_seed["1"]["resolved_harmful_steps"]) & set(by_seed["2"]["resolved_harmful_steps"]))
            paired_helpful = sorted(set(by_seed["1"]["resolved_helpful_steps"]) & set(by_seed["2"]["resolved_helpful_steps"]))
            report[metric][term] = dict(per_seed=by_seed, paired_resolved_harmful_steps=paired_harmful,
                                        paired_resolved_harmful_count=len(paired_harmful), paired_resolved_helpful_steps=paired_helpful,
                                        paired_resolved_helpful_count=len(paired_helpful),
                                        paired_three_of_four_harmful_rule_satisfied=len(paired_harmful) >= 3,
                                        final_rule_available=complete,
                                        original_mechanism_gate_metric=metric in ("A1", "A3"),
                                        secondary_sensitivity=metric in SECONDARY)
    return report


def gradient_rows(results):
    rows = []
    for tag, result in results.items():
        for variant, cohort_key in (("raw", "per_cohort_raw"), ("saved_second_moment_preconditioned", "per_cohort_preconditioned")):
            report = result[variant]
            for group in GROUPS:
                rec = report if group == "all_backbone" else report["groups"][group]
                for term in TERMS:
                    term_rec = report["terms"][term] if group == "all_backbone" else None
                    projection = term_rec["additive_projection"] if term_rec else rec["additive_projection"][term]
                    cohort_shares = [r["terms"][term]["additive_projection"] if group == "all_backbone" else r["groups"][group]["additive_projection"][term] for r in result[cohort_key]]
                    rows.append(dict(checkpoint=tag, seed=result["seed"], step=result["step"], variant=variant, ViT_group=group,
                                     term=term, additive_projection=projection, group_total_norm=rec["total_norm"],
                                     norm_ratio_not_share=term_rec.get("norm_ratio_not_share") if term_rec else None,
                                     cosine_with_total=term_rec.get("cosine_with_total") if term_rec else None,
                                     per_cohort_additive_projection=cohort_shares,
                                     positive_projection_cohorts=sum(v is not None and v > 0 for v in cohort_shares),
                                     negative_projection_cohorts=sum(v is not None and v < 0 for v in cohort_shares),
                                     unavailable_projection_cohorts=sum(v is None for v in cohort_shares)))
    return rows


def build_summary(input_dir, part_a_path, verify_current=True):
    results, invalid, missing, files = {}, {}, [], {}
    for seed in SEEDS:
        for step in STEPS:
            tag = f"s{seed}_{step}"
            path = input_dir / (tag + ".json")
            if not path.is_file():
                missing.append(tag)
                continue
            try:
                results[tag] = validate(read_json(path), seed, step)
                files[tag] = dict(path=str(path), sha256=sha(path))
            except (KeyError, TypeError, ValueError, OSError) as error:
                invalid[tag] = str(error)
    pins = collect_pins(results, verify_current)
    complete = len(results) == 8 and not missing and not invalid and pins["consistent"]
    part_a = part_a_condition(part_a_path)
    signs = sign_counts(results, complete)
    witnesses = [{"metric": metric, "term": term, "paired_steps": rec["paired_resolved_harmful_steps"]}
                 for metric in ("A1", "A3") for term, rec in signs[metric].items() if rec["paired_three_of_four_harmful_rule_satisfied"]]
    probe_witnesses = [term for term, rec in signs["probe"].items() if rec["paired_three_of_four_harmful_rule_satisfied"]]
    if not complete:
        status = "incomplete_no_final_reading"
    elif witnesses and part_a["concrete_suspicion_part_A_condition"]:
        status = "concrete_local_geometry_suspicion_not_cause"
    elif not witnesses and part_a["original_negative_part_A_condition"]:
        status = "original_negative_conjunction_satisfied"
    else:
        status = "mixed_or_weak"
    panel_path = input_dir / "panel_metadata.json"
    panel = read_json(panel_path) if panel_path.is_file() else None
    return dict(schema="corrected_part_B_summary_v1", generated_utc=datetime.now(timezone.utc).isoformat(),
                input_dir=str(input_dir), expected_production_results=8, valid_production_results=len(results),
                complete=complete, missing_results=missing, invalid_results=invalid, source_pins=pins,
                summary_source=dict(path=str(Path(__file__)), sha256=sha(__file__)), input_files=files,
                numerical_scope="CPU FP32/reference Mamba at saved weights; no GPU BF16 arithmetic/parity claim; no optimizer update.",
                metric_categories=dict(primary_diagnostics=list(PRIMARY), original_mechanism_gate=["A1", "A3"], secondary_sensitivities=list(SECONDARY)),
                part_A=part_a, panel_metadata=panel, sign_consistency=signs,
                interpretation=dict(status=status, original_mechanism_witnesses=witnesses, probe_diagnostic_witnesses=probe_witnesses,
                                    final_only_when_eight_results_complete=True,
                                    note="A consistent first-order proxy effect is a local geometry suspicion, not a cause of R68 D performance, an integrated training effect, a finite AdamW step, or authorization for an ablation. Secondary controls and probe-only effects cannot trigger the original mechanism gate."),
                checkpoints={tag: checkpoint_detail(result) for tag, result in results.items()}, gradient_shares_by_ViT_group=gradient_rows(results))


def fmt(value):
    return "unavailable" if value is None else f"{value:.4g}"


def span(values):
    values = [v for v in values if v is not None]
    return "unavailable" if not values else f"{fmt(min(values))}…{fmt(max(values))}"


def markdown(summary):
    lines = ["# Corrected backbone Part B summary", "", f"**Complete: {str(summary['complete']).lower()} — {summary['valid_production_results']}/8 valid production results.**",
             "", "Reading: `" + summary["interpretation"]["status"] + "`.", "", summary["numerical_scope"],
             "A harmful sign is resolved only beyond the predeclared numerical guard. The original gate requires the same A1/A3 term at three identical checkpoint steps in both seeds. Probe and secondary metrics do not replace that gate.", ""]
    if summary["missing_results"]:
        lines += ["Missing: " + ", ".join(summary["missing_results"]) + ".", ""]
    if summary["invalid_results"] or not summary["source_pins"]["consistent"]:
        lines += ["Validation/source-pin problems are recorded in `summary.json`; no final reading is available.", ""]
    pa = summary["part_A"]
    lines += ["## Preserved Part A condition", "", "| Metric | MoP s1 − Raw | Relative magnitude | Paired interval | Materially worse |", "|---|---:|---:|---|---|"]
    for metric, r in pa["metrics"].items():
        lines.append(f"| {metric} | {fmt(r['difference'])} | {fmt(100*r['absolute_difference_over_abs_raw'])}% | [{fmt(r['paired_interval'][0])}, {fmt(r['paired_interval'][1])}] | {r['materially_worse']} |")
    lines += ["", f"Original negative Part A condition: **{pa['original_negative_part_A_condition']}**. Concrete-suspicion Part A condition: **{pa['concrete_suspicion_part_A_condition']}**. A Part B absence alone cannot satisfy the original negative conjunction.", ""]
    for title, metrics in (("Primary diagnostic sign counts", PRIMARY), ("Secondary sensitivity sign counts", SECONDARY)):
        lines += ["## " + title, "", "Counts below are resolved harmful checkpoint means; missing/unresolved values do not count.", "", "| Metric | Term | s1 / 4 | s2 / 4 | Paired / 4 | Paired steps |", "|---|---|---:|---:|---:|---|"]
        for metric in metrics:
            for term, r in summary["sign_consistency"][metric].items():
                steps = ", ".join(map(str, r["paired_resolved_harmful_steps"])) or "—"
                lines.append(f"| {metric} | {term} | {r['per_seed']['1']['resolved_harmful_count']} | {r['per_seed']['2']['resolved_harmful_count']} | {r['paired_resolved_harmful_count']} | {steps} |")
        lines += [""]
    lines += ["## Gradient allocation by true ViT group", "", "Cells are min…max additive projection across available checkpoint means. These descriptive ranges preserve sign reversals; they are not an average update or a consistency gate. Exact checkpoint and all four cohort values are in `summary.json`. Shares can be negative or exceed one.", ""]
    for variant in VARIANTS:
        lines += ["**" + variant + "**", "", "| ViT group | " + " | ".join(TERMS) + " |", "|---|" + "---:|"*len(TERMS)]
        for group in GROUPS:
            cells = [span([r["additive_projection"] for r in summary["gradient_shares_by_ViT_group"] if r["variant"] == variant and r["ViT_group"] == group and r["term"] == term]) for term in TERMS]
            lines.append("| " + group + " | " + " | ".join(cells) + " |")
        lines += [""]
    lines += ["## Cohort agreement and cancellation", "", "Cross-cohort coherence is ||Σg||/Σ||g||; ranges span available checkpoints. Every metric/term also retains all four effects, raw sign counts, resolved harmful counts, spread and effect-cancellation ratios in `summary.json`.", "", "| Term | Raw coherence | Preconditioned coherence |", "|---|---:|---:|"]
    for term in TERMS:
        rows = summary["checkpoints"].values()
        raw = span([r["raw_gradient_cross_batch_coherence"][term] for r in rows])
        pre = span([r["preconditioned_gradient_cross_batch_coherence"][term] for r in rows])
        lines.append(f"| {term} | {raw} | {pre} |")
    lines += ["", "Source pins, exact support/episode counts, numerical checks and immutable Part A SHA256 are recorded in `summary.json`. Binary/checkpoint pins are preserved from the producer; the summarizer never loads weights or tensors.", "", summary["interpretation"]["note"], ""]
    return "\n".join(lines)


def write_outputs(output_dir, summary):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (("summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"), ("SUMMARY.md", markdown(summary))):
        target = output_dir / name
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(target)


def mock_result(seed, step):
    shares = {term: 1/len(TERMS) for term in TERMS}
    report = dict(total_norm=1., terms={term: dict(additive_projection=v, norm_ratio_not_share=.2, cosine_with_total=.5) for term, v in shares.items()},
                  groups={group: dict(total_norm=.1, additive_projection=shares.copy()) for group in GROUPS[1:]})
    effects = {metric: dict(value=.1, effect_per_term={t: 1. for t in TERMS}, numerical_sign_tolerance={t: .01 for t in TERMS},
                           resolved_harmful={t: True for t in TERMS}, resolved_helpful={t: False for t in TERMS},
                           per_TRAIN_batch_effects={t: [1.]*4 for t in TERMS}, per_batch_resolved_harmful_counts={t: 4 for t in TERMS}, cancellation_ratio=1.) for metric in PRIMARY + SECONDARY}
    return dict(seed=seed, step=step, CPU_FP32=True, Mamba_backend="reference", train_batches=4,
                parameter_selection="encoder.backbone ONLY; CLS projector excluded", sources_sha256={"mock/"+suffix: "a"*64 for suffix in PIN_SUFFIXES},
                checks=[dict(BN_num_batches_delta=[1,1,1], BN_reset_to_checkpoint_before_cohort=True,
                             mse_path_gradient_sum_relative_error=1e-7, ViT_first_micro_gradient_sum_relative_error=1e-7)]*4,
                metric_VJP_check=dict(ViT_first_micro_gradient_sum_relative_error=1e-7),
                raw=report, saved_second_moment_preconditioned=report, per_cohort_raw=[report]*4, per_cohort_preconditioned=[report]*4,
                raw_gradient_cross_batch_coherence={t: .8 for t in TERMS}, preconditioned_gradient_cross_batch_coherence={t: .7 for t in TERMS}, first_order_effects=effects)


def self_test():
    with tempfile.TemporaryDirectory(prefix="part_b_summary_mock_") as tmp:
        directory = Path(tmp)
        pa = directory / "part_a.json"
        pa.write_text(json.dumps(dict(raw=dict(A1_transport_ratio=.1, A3_position_share=.1), **{"mop_s1@10000": dict(A1_transport_ratio=.12, A3_position_share=.13), "mop_s1@10000_minus_raw": dict(A1=[.01,.03], A3=[.02,.04])})))
        data = {}
        for seed in SEEDS:
            for step in STEPS:
                data[(seed, step)] = mock_result(seed, step)
                (directory/f"s{seed}_{step}.json").write_text(json.dumps(data[(seed, step)]))
        result = build_summary(directory, pa, False)
        assert result["complete"] and result["interpretation"]["status"] == "concrete_local_geometry_suspicion_not_cause"
        assert result["sign_consistency"]["A1"]["cls_pred"]["paired_resolved_harmful_count"] == 4
        # Each seed has three harmful steps, but only two are the same steps.
        for seed, step in ((1, 1000), (2, 10000)):
            for metric in PRIMARY + SECONDARY:
                rec = data[(seed, step)]["first_order_effects"][metric]
                rec["effect_per_term"]["cls_pred"] = -.5
                rec["per_TRAIN_batch_effects"]["cls_pred"] = [-.5]*4
                rec["resolved_harmful"]["cls_pred"] = False
                rec["resolved_helpful"]["cls_pred"] = True
                rec["per_batch_resolved_harmful_counts"]["cls_pred"] = 0
            (directory/f"s{seed}_{step}.json").write_text(json.dumps(data[(seed, step)]))
        result = build_summary(directory, pa, False)
        rec = result["sign_consistency"]["A1"]["cls_pred"]
        assert rec["per_seed"]["1"]["resolved_harmful_count"] == rec["per_seed"]["2"]["resolved_harmful_count"] == 3
        assert rec["paired_resolved_harmful_count"] == 2 and not rec["paired_three_of_four_harmful_rule_satisfied"]
        # Complete probe/sensitivity positives alone cannot trigger the mechanism gate.
        for key, record in data.items():
            for metric in ("A1", "A3"):
                for term in TERMS:
                    rec = record["first_order_effects"][metric]
                    rec["effect_per_term"][term] = .001
                    rec["per_TRAIN_batch_effects"][term] = [.001]*4
                    rec["resolved_harmful"][term] = rec["resolved_helpful"][term] = False
                    rec["per_batch_resolved_harmful_counts"][term] = 0
            (directory/f"s{key[0]}_{key[1]}.json").write_text(json.dumps(record))
        result = build_summary(directory, pa, False)
        assert result["complete"] and result["interpretation"]["status"] == "mixed_or_weak"
        assert result["interpretation"]["probe_diagnostic_witnesses"]
        assert result["sign_consistency"]["A1"]["router_ce"]["per_seed"]["1"]["unresolved_steps"] == list(STEPS)
        # A smoke-sized production file is invalid, and a missing file is incomplete.
        data[(1,1000)]["train_batches"] = 1
        (directory/"s1_1000.json").write_text(json.dumps(data[(1,1000)]))
        result = build_summary(directory, pa, False)
        assert not result["complete"] and "s1_1000" in result["invalid_results"]
        (directory/"s1_1000.json").unlink()
        result = build_summary(directory, pa, False)
        assert not result["complete"] and "s1_1000" in result["missing_results"]
        data[(1,1000)]["train_batches"] = 4
        (directory/"s1_1000.json").write_text(json.dumps(data[(1,1000)]))
        # Mechanical failures cannot become a final scientific reading.
        bad = read_json(directory/"s1_1000.json")
        bad["checks"][0]["BN_num_batches_delta"] = [1,2,1]
        (directory/"s1_1000.json").write_text(json.dumps(bad))
        result = build_summary(directory, pa, False)
        assert not result["complete"] and "s1_1000" in result["invalid_results"]
        (directory/"s1_1000.json").write_text(json.dumps(data[(1,1000)]))
        data[(2,10000)]["sources_sha256"]["mock/part_b_v2.py"] = "b"*64
        (directory/"s2_10000.json").write_text(json.dumps(data[(2,10000)]))
        result = build_summary(directory, pa, False)
        assert not result["complete"] and result["source_pins"]["conflicting_pins"]
        write_outputs(directory/"summary_output", result)
        assert read_json(directory/"summary_output/summary.json")["complete"] is False
        assert "saved_second_moment_preconditioned" in (directory/"summary_output/SUMMARY.md").read_text()
    print(json.dumps(dict(self_test="passed", checks=["eight-result completeness", "paired same-step intersection", "numerically unresolved effects", "probe/secondary cannot trigger gate", "one-cohort rejection", "mechanical check rejection", "missing result", "mixed source pins", "JSON/Markdown output"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--part-a", type=Path, default=DEFAULT_PART_A)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    summary = build_summary(args.input_dir.resolve(), args.part_a.resolve())
    write_outputs((args.output_dir or args.input_dir).resolve(), summary)
    print(json.dumps(dict(complete=summary["complete"], valid_production_results=summary["valid_production_results"], missing=summary["missing_results"], invalid=summary["invalid_results"], interpretation=summary["interpretation"]["status"])))


if __name__ == "__main__":
    main()
