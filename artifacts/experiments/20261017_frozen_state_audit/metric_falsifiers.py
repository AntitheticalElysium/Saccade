"""Small CPU-only falsifiers for the registered frozen-state evaluation metrics.

No model/checkpoint imports, diagnosis frames, training, or production writes.
AST-extract the actual AP/AUC/shift implementations, hash their source files,
and record synthetic examples. Usage: .venv/bin/python <this file>
"""
import ast
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import torch

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "artifacts/eda/frozen_state_audit_v1/metric_falsifiers.json"
AP_SOURCE = ROOT / "artifacts/experiments/20261016_spatial_encoder/spatial_eval_v2.py"
SHIFT_SOURCE = ROOT / "artifacts/experiments/20261015_whiteboard/objective_audit.py"


def load_function(path, name, namespace):
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def grouped_ap(scores, labels):
    """Threshold AP: sum precision at each distinct threshold times recall gain.

    Tied scores are one threshold group; example order cannot change the result.
    """
    scores, labels = scores.double(), labels.bool()
    if not bool(labels.any()):
        return None
    order = scores.argsort(descending=True)
    ordered, labels = scores[order], labels[order].double()
    _, counts = torch.unique_consecutive(ordered, return_counts=True)
    ends = counts.cumsum(0) - 1
    tp = labels.cumsum(0)[ends]
    increments = torch.diff(torch.cat([torch.zeros(1, dtype=torch.float64), tp]))
    precision = tp / (ends + 1)
    return float((precision * increments).sum() / labels.sum())


def main():
    ns = {"torch": torch, "SH": ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))}
    original_ap = load_function(AP_SOURCE, "average_precision", ns)
    auc = load_function(AP_SOURCE, "auc_tie", ns)
    shift = load_function(SHIFT_SOURCE, "shift_of", ns)

    scores = torch.zeros(4)
    permutations = [torch.tensor([1, 1, 0, 0]), torch.tensor([0, 0, 1, 1])]
    tie_cases = [
        {"scores": scores.tolist(), "labels": y.tolist(),
         "registered_ap": original_ap(scores, y), "tie_grouped_ap": grouped_ap(scores, y),
         "tie_aware_auc": auc(scores, y)} for y in permutations
    ]
    assert tie_cases[0]["registered_ap"] != tie_cases[1]["registered_ap"]
    assert all(x["tie_grouped_ap"] == 0.5 for x in tie_cases)

    # Two root states have known Bernoulli probabilities .6 and .2. These five
    # outcomes per root have nonzero probability under that generating process.
    y_by_root = torch.tensor([[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]])
    labels = y_by_root.flatten()
    finite_loo = ((y_by_root.sum(1, keepdim=True) - y_by_root) / 4).flatten()
    true_p = torch.tensor([[0.6] * 5, [0.2] * 5], dtype=torch.float64).flatten()
    reference = {}
    for name, s in (("finite_loo_frequency", finite_loo), ("known_true_probability", true_p)):
        reference[name] = {
            "scores": s.tolist(), "tie_grouped_ap": grouped_ap(s, labels),
            "tie_aware_auc": auc(s, labels),
            "brier": float((s.double() - labels.double()).pow(2).mean()),
        }
    assert reference["known_true_probability"]["tie_aware_auc"] > reference["finite_loo_frequency"]["tie_aware_auc"]
    assert reference["known_true_probability"]["brier"] < reference["finite_loo_frequency"]["brier"]

    # An additional possible realization under the same known probabilities
    # falsifies an AP-ceiling reading with correct tie grouping as well.
    y_ap = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
    loo_ap = ((y_ap.sum(1, keepdim=True) - y_ap) / 4).flatten()
    ap_reference = {
        "labels_by_root": y_ap.tolist(), "known_root_probabilities": [0.6, 0.2],
        "finite_loo_scores": loo_ap.tolist(),
        "finite_loo_tie_grouped_ap": grouped_ap(loo_ap, y_ap.flatten()),
        "known_true_probability_tie_grouped_ap": grouped_ap(true_p, y_ap.flatten()),
    }
    assert ap_reference["known_true_probability_tie_grouped_ap"] > ap_reference["finite_loo_tie_grouped_ap"]

    # A homogeneous tile grid cannot identify camera motion; every candidate
    # shift has zero overlap mismatch. The source function picks the first.
    homogeneous = torch.zeros(63)
    alignment = {
        "grid_shape": [7, 9], "all_tiles": 0,
        "candidate_shifts": [list(x) for x in ns["SH"]],
        "overlap_mismatch_each_candidate": [0.0] * len(ns["SH"]),
        "returned_shift": list(shift(homogeneous, homogeneous)),
        "interpretation": "Tile matching is ambiguous here; the returned shift is a tie-breaking choice, not verified camera displacement.",
    }
    result = {
        "source_hashes_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (AP_SOURCE, SHIFT_SOURCE, Path(__file__).resolve())
        },
        "torch_version": torch.__version__, "threads": torch.get_num_threads(),
        "device": "cpu", "synthetic_only": True,
        "tie_permutation_cases": tie_cases,
        "finite_loo_reference": {
            "labels_by_root": y_by_root.tolist(), "known_root_probabilities": [0.6, 0.2],
            "metrics": reference,
            "interpretation": "A finite four-sibling LOO frequency is a noisy reference, not an upper bound. Proper tied AP is equal in this two-root example; known true probabilities have strictly better AUC and Brier, independently of the AP tie defect. This does not quantify any real world's E2 scores.",
        },
        "additional_finite_loo_ap_counterexample": ap_reference,
        "alignment_ambiguity": alignment,
        "limits": "These synthetic counterexamples test metric interpretation only. No diagnosis endpoint or checkpoint score was computed.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "tie_cases": tie_cases, "loo_metrics": reference,
                      "alignment_returned_shift": alignment["returned_shift"]}, indent=2))


if __name__ == "__main__":
    main()
