"""Read historical D/IC/PI source, contracts and mmap checkpoint metadata only.

No model construction, forward pass, simulator, GPU or training. Writes only the
isolated historical_lineage.json report. Run from any cwd with the repo venv.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/eda/encoder_recipe_audit_v1/historical_lineage.json"
OLD = "artifacts/eda/levers_tworlds_v1/"
ORACLE = "artifacts/eda/oracle_v1/"
PATHS = {
    "D_scratch_L6": OLD + "corrt_raw_teacher_s7_fmamba_di_u36000.pt",
    "D_L16": OLD + "corrt_rawlong_teacher_s7_fmamba_di_L16b40_from36000.pt",
    "D_control": ORACLE + "worlds/control_deltairis_from_corrt_rawlong_teacher_s7_fmamba_di_L16b40_from36000_u3000_b16.pt",
    "D_DV16_wrapper": ORACLE + "paired_event/training/paired_u0000.pt",
    **{f"{arm}_s{s}": ORACLE + f"transport/{arm}_seed{s}/{arm}_u3000.pt"
       for arm in ("ic", "pi") for s in (1, 2)},
}
SOURCES = [
    "artifacts/experiments/20260921_readout_ladder/spatial.py",
    "artifacts/experiments/20260927_levers/tworld.py",
    "artifacts/experiments/20261012_oracle/oracle_world.py",
    "artifacts/experiments/20261012_oracle/build.py",
    "artifacts/experiments/20261012_oracle/direct_train.py",
    "artifacts/experiments/20261012_oracle/direct_data.py",
    "artifacts/experiments/20261012_oracle/paired_train.py",
    "artifacts/experiments/20261012_oracle/paired_model.py",
    "artifacts/experiments/20261012_oracle/transport_ic_train.py",
    "artifacts/experiments/20261012_oracle/transport_model.py",
    "artifacts/experiments/20261015_whiteboard/pi_train.py",
    "artifacts/experiments/20261015_whiteboard/pi_model.py",
    "artifacts/experiments/20261015_whiteboard/dv16.py",
    "artifacts/experiments/20261012_oracle/loss_intervention.py",
    "artifacts/experiments/20261012_oracle/TRANSPORT_IC_PREREG.md",
    "artifacts/experiments/20261012_oracle/TRANSPORT_PI_PREREG.md",
    "d4mj/train.py", "d4mj/data.py", "d4mj/mamba_recurrence.py",
    "artifacts/experiments/20260927_levers/lane131.sh",
    "artifacts/experiments/20260927_levers/lib.sh",
]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads((ROOT / path).read_text())


def checkpoint_metadata(rel):
    path = ROOT / rel
    d = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    hist = d.get("history", [])
    out = {"path": rel, "bytes": path.stat().st_size, "sha256": sha(path),
           "top_level_keys": list(d), "args": d.get("args"), "update": d.get("update"),
           "arm": d.get("arm"), "name": d.get("name"), "contract_id": d.get("contract_id"),
           "recorded_script_sha256": d.get("script_sha256"),
           "history": {"entries": len(hist), "first": hist[0] if hist else None,
                       "last": hist[-1] if hist else None},
           "world_tensors": len(d["world"]),
           "world_state_elements": sum(t.numel() for t in d["world"].values())}
    if "oracle" in d:
        out["oracle_weights_all_zero"] = all(not bool(t.count_nonzero()) for t in d["oracle"].values())
    return out


def main():
    ck = {name: checkpoint_metadata(path) for name, path in PATHS.items()}
    bridge_config = torch.load(ROOT / "artifacts/lewm_m4_canonical/raw/bridge/step-002000.pt",
                               map_location="cpu", mmap=True, weights_only=False)["config"]
    stages = [
        {"stage": "D_scratch_L6", "updates": 36000, "batch_windows": 40, "frames": 6,
         "loss_positions_per_window": 5, "teacher_target_occurrences": 36000 * 40 * 5,
         "initialization": "fresh downstream world, seed7; pretrained frozen Raw token input",
         "loss": "mean element MSE +0.1 mean element MAE +0.01 mean frame maximum element squared error"},
        {"stage": "D_L16", "updates": 6000, "batch_windows": 40, "frames": 16,
         "loss_positions_per_window": 15, "teacher_target_occurrences": 6000 * 40 * 15,
         "initialization": "D_scratch_L6 weights; time table tiled from6 to16; fresh phase AdamW",
         "loss": "same D loss"},
        {"stage": "D_control", "updates": 3000, "batch_windows": 16, "frames": 16,
         "loss_positions_per_window": 15, "teacher_target_occurrences": 3000 * 16 * 15,
         "initialization": "D_L16 weights; fresh phase AdamW; oracle conditioning unused and zero",
         "loss": "same D loss"},
    ]
    assert ck["D_scratch_L6"]["args"]["init"] == "None"
    assert ck["D_scratch_L6"]["args"]["recon"] == "deltairis"
    assert ck["D_L16"]["args"]["init"] == PATHS["D_scratch_L6"]
    assert ck["D_control"]["args"]["init"] == PATHS["D_L16"]
    assert ck["D_DV16_wrapper"]["update"] == 0

    # Bounded tensor equality verifies that the wrapper did not add optimization.
    parent = torch.load(ROOT / PATHS["D_control"], map_location="cpu", mmap=True, weights_only=False)
    wrapper = torch.load(ROOT / PATHS["D_DV16_wrapper"], map_location="cpu", mmap=True, weights_only=False)
    shared = list(parent["world"])
    inheritance = {"D_parent_tensors": len(shared),
                   "all_D_parent_tensors_equal_in_wrapper": all(torch.equal(v, wrapper["world"][k]) for k, v in parent["world"].items()),
                   "wrapper_completion_unused_by_DV16_reference": True,
                   "source": "dv16.load_world + imagine_pass(kind='paired') uses reference(), not completion()"}
    del parent, wrapper

    contracts = {}
    for arm in ("ic", "pi"):
        for s in (1, 2):
            rel = ORACLE + f"transport/{arm}_seed{s}/contract.json"
            con = read_json(rel)
            training = read_json(ORACLE + f"transport/{arm}_seed{s}/training.json")
            contracts[f"{arm}_s{s}"] = {"path": rel, "sha256": sha(ROOT / rel),
                                        "contract": con, "training_update": training["update"],
                                        "completed": training.get("completed"),
                                        "source_pin_matches_current": {
                                            p: sha(ROOT / p) == h for p, h in con["sources_inputs"].items()
                                            if (ROOT / p).exists() and not p.endswith(".pt")},
                                        "D_wrapper_pin_matches": con["sources_inputs"][PATHS["D_DV16_wrapper"]] == ck["D_DV16_wrapper"]["sha256"]}

    short = read_json("artifacts/eda/spatial_pool_v1/pool.json")
    long = read_json("artifacts/eda/levers_mamba_long_pools_v1/raw/manifest.json")
    bright = read_json(ORACLE + "direct_generator/data/manifest.json")
    labels = torch.load(ROOT / "artifacts/eda/levers_mamba_long_pools_v1/raw/labels.pt", map_location="cpu", mmap=True, weights_only=False)
    valid = torch.from_numpy(np.load(ROOT / (ORACLE + "layouts_valid.npy")))
    valid_counts = {"main": int((~labels["terminal"] & valid).sum()),
                    "terminal": int((labels["terminal"] & valid).sum())}
    dataset = {
        "D_L6": {"pool_rows": short["windows"], "main_rows_before_holdout": short["main"],
                  "heldout_main_rows": 2048, "training_main_rows": short["main"] - 2048,
                  "terminal_rows": short["terminal"],
                  "sampler": "uniform with replacement over remaining main+all terminal row indices",
                  "terminal_row_probability": 8071 / (24576 - 2048 + 8071),
                  "brightness_filter": False, "event_oversampling": "terminal-ending windows; no mob/event labels in loss"},
        "D_L16": {"pool_rows": long["row_count"], "main_rows": int((~labels["terminal"]).sum()),
                   "terminal_rows": int(labels["terminal"].sum()),
                   "sampler": "Bernoulli terminal branch p8071/30599: end-aligned start48; otherwise uniform main row and start0..48",
                   "brightness_filter": False},
        "D_control": {"eligible_rows_layout_replay_valid": valid_counts,
                       "sampler": "same terminal mixture/start rule as D_L16, restricted by layouts_valid",
                       "labels_used_for_gradient": False, "restriction": "support-v2 rows with available replay layouts",
                       "validity_origin": "build.py: episode_id prefix support-v2, then valid iff replay-derived segment has64frames; expert_v1 unsupported. Not a reader/mob-presence/attack-score threshold; simulator-derived layout availability/source selection, with sampled render/token consistency checks."},
        "IC_PI": {k: bright[k] for k in ("eligible_windows", "candidate_windows", "TRAIN_pool_rows", "eligible_pool_rows",
                                          "TRAIN_episodes", "eligible_episodes", "terminal_metadata_windows", "source_windows",
                                          "unique_factual_transitions", "scored_transition_exposures", "target_first_frame_bright_fraction")},
    }
    dataset["IC_PI"].update({"selection": bright["contract"]["selection"],
                               "sampler": "uniform eligible (pool_row,start) ledger, with replacement; no extra terminal mixture",
                               "terminal_row_metadata_share_of_eligible_windows": bright["terminal_metadata_windows"] / bright["eligible_windows"],
                               "caution": "Ledger transition exposures are all eligible entries, not actual sampled event counts; windows overlap and long rows can repeat episodes."})

    result = {
        "scope": "CPU metadata/mmap and bounded parent tensor equality only; no model/simulator execution",
        "checkpoints": ck, "D_stages": stages, "D_cumulative_updates": sum(x["updates"] for x in stages),
        "D_teacher_target_occurrences": sum(x["teacher_target_occurrences"] for x in stages),
        "D_wrapper_inheritance": inheritance, "adaptation_contracts": contracts,
        "architecture": {"input": "81x192 frozen Raw post-backbone tokens with extra affine-free per-token LN, fp16 disk cache",
                         "hidden_width": 256, "factorized_blocks": 6, "per_frame_spatial_attention_heads": 4,
                         "slots_per_frame_including_action": 82, "ff_hidden": 1024,
                         "temporal_mixer": "per-screen-slot FunctionalMamba2; fresh zero carry on every window call",
                         "mamba_settings_from_bridge": bridge_config["dynamics"],
                         "effective_chunk_size": 64,
                         "readout": "CorrT softmax over self/4neighbor/generated192D candidates; action/frame and target-tile gates; final affine-free LN",
                         "persistent_runtime_carry_across_imagination_calls": False},
        "optimizer_precision": {"bridge_agent_config": bridge_config["agent"],
                                "runtime": bridge_config["runtime"],
                                "optimizer": "fresh phase AdamW at each distinct stage; lr1e-4 linear warmup1000 then constant, beta(.9,.999), eps1e-8, wd.01 except upstream no-decay flags; ordinary vectors/biases decay",
                                "gradient_clip_global_norm": 1.0,
                                "model_autocast": "bfloat16", "point_loss_accumulation": "float32",
                                "triton_f32": "ieee exported for scratch D by lib.sh; IC/PI BASE.settings asserts ieee and disables TF32",
                                "scratch_D_tf32_flags": "not explicitly pinned by tworld.py/lib.sh; do not infer from later BASE.settings"},
        "adaptations": {"IC_and_PI_are_independent_branches_from_D": True, "updates_each": 3000,
                         "batch_windows": 16, "frames": 16, "loss_positions": 15,
                         "additional_teacher_target_occurrences_each": 720000,
                         "cumulative_updates_each": 48000, "cumulative_teacher_target_occurrences_each": 12240000,
                         "both_adaptation_seed_sets_share_D_seed7_parent": True,
                         "IC_loss": "D loss on all81 tokens after inferred MAP swap + canonical proposal soft CE weight1",
                         "PI_loss": "D loss on all81 tokens + chance CE + edit-gate BCE + scroll CE, each unweighted sum",
                         "IC_versions": "final v3 only; v1 flipped-sign and v2 global-prior runs stopped and are not ancestors",
                         "PI_is_not_warmstarted_from_IC": True},
        "training_mode": {"all_D_IC_PI_stages": "causal teacher-forced one-step losses on every adjacent position; no recursive self-fed training term",
                          "15_positions_are_independent_transitions": False,
                          "positions_share_window_history": True,
                          "new_10k_patch_control": "128windows x2predicted transitions x10000 =2,560,000 target occurrences; two-frame predictor context; JointSampler uniform over eligible TRAIN windows without bright/terminal filter"},
        "historical_DV16_context": {"observed_root_frames": 8, "maximum_recent_history_frames": 15,
                                     "model_call_includes_one_zero_future_placeholder": True,
                                     "horizon": 16, "D_samples": 1, "IC_PI_samples": 4},
        "datasets": dataset,
        "exposure_limits": {"exact_semantic_attack_mob_event_training_exposures": None,
                            "reason": "No exact simulator semantic event ledger is bound to the historical sampled training occurrences; not inferred from reader proxies or endpoint labels.",
                            "nominal_target_occurrences": "Counts include repeated windows/positions; not independent unique transitions."},
        "sources_sha256": {p: sha(ROOT / p) for p in SOURCES},
        "source_script_sha256": sha(Path(__file__).resolve()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "D_updates": result["D_cumulative_updates"],
                      "D_targets": result["D_teacher_target_occurrences"], "inheritance": inheritance,
                      "control_eligible_rows": valid_counts, "bright_windows": bright["eligible_windows"]}, indent=2))


if __name__ == "__main__":
    main()
