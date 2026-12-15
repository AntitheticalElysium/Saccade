"""Independent receipts for the S1 smoke including a genuine unexpected DEV return."""

import json
from pathlib import Path

import numpy as np
import torch
from saccade import train as T
from saccade.eval import ap1 as A, ap1_metrics as Q, s1 as S

HERE = Path(__file__).resolve().parent


def main():
    root = HERE / "run/wide"
    results = json.loads((root / "results.json").read_text())
    assert results["scope"] == "smoke" and results["s3_perception_blocker"]["status"] == "unmeasured"
    assert results["sources"] == A.evaluation_sources()
    data = results["s1_ap1"]
    labels = S.first_episodes(dict(np.load(S.LABELS / "s0_dev_labels.npz")), results["dev_episodes"])
    reader = S.load_reader(root / "results.reader.pt", T.ROOT / results["checkpoint"], "cpu")
    assert T.file_sha256(root / "results.samples.npz") == data["samples"]["sha256"]
    archive = dict(np.load(root / "results.samples.npz", allow_pickle=False))
    ep, ts = archive["episode"], archive["time"]
    rng = np.random.default_rng(0)
    lens = labels["ep_T"]
    expected = rng.choice(len(lens), 192, p=lens / lens.sum())
    assert np.array_equal(ep, expected)
    assert np.array_equal(ts, [rng.integers(1, lens[j] + 1) for j in ep])
    rare = Q.changed_returns(labels)
    assert len(rare) > 0 and np.array_equal(rare, archive["different_on_return"])
    assert len(archive["generated_p"]) == len(archive["prior_p"]) == 192
    assert len(archive["different_intact_p"]) == len(archive["different_prior_p"]) == len(rare)
    e, t, c, u, w, previous, current = rare.T
    for name in ("intact", "prior"):
        pred = Q.terrain(
            reader,
            torch.from_numpy(archive[f"different_{name}_p"]),
            torch.from_numpy(archive[f"different_{name}_v"]),
            "cpu",
        )
        label = pred[np.arange(len(rare)), c]
        for target, value in [("old", previous), ("new", current)]:
            stats = data["different_on_return_census"][target + "_ground_intact_vs_prior"]
            assert stats["mean" if name == "intact" else "reference"] == float((label == value).mean())
    report = {
        k: results[k]
        for k in (
            "scope",
            "checkpoint_sha256",
            "sources",
            "train_episodes",
            "dev_episodes",
            "elapsed_seconds",
            "peak_gpu_bytes",
            "peak_host_kib",
        )
    }
    report["supplement"] = data["different_on_return_census"]
    report["untouched_main_draws"] = len(ep)
    report["alternative_games"] = data["engine_forks"]["games"]
    report["eye"] = results["eye"]["policy"]
    report["archive"] = data["place"]["archive"]["ground_from_real"]
    report["reader_hash"] = results["reader"]["sha256"]
    report["samples_hash"] = data["samples"]["sha256"]
    report["power"] = results["s1_3"]["power_status"]
    (HERE / "wide.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print("verified", report["alternative_games"], len(rare), report["elapsed_seconds"])


if __name__ == "__main__":
    main()
