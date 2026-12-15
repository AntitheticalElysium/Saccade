"""Compare both end-to-end smoke runs. Check stored samples can be rejoined without re-running the world."""

import json
from pathlib import Path

import numpy as np
import torch

from saccade import train as T
from saccade.eval import ap1_metrics as Q, ap1_replay as R, ap1 as A, s1 as S

here = Path(__file__).parent


def main():
    first, last = [json.loads((here / "run" / p / "results.json").read_text()) for p in ("smoke", "final")]
    for k in ("scope", "s1_1", "s1_2", "s1_3", "s1_4", "eye", "s3_perception_blocker", "checkpoint_sha256"):
        assert first[k] == last[k], k
    report = last["s1_ap1"]
    for k in ("movement", "paired_movement", "place", "current_read_mse_differences"):
        assert first["s1_ap1"][k] == report[k], k
    assert last["scope"] == "smoke" and last["s3_perception_blocker"]["status"] == "unmeasured"
    ckpt = T.ROOT / last["checkpoint"]
    assert last["checkpoint_sha256"] == T.file_sha256(ckpt)
    reader = S.load_reader(T.ROOT / last["reader"]["path"], ckpt, "cpu")
    saved = report["samples"]
    path = T.ROOT / saved["path"]
    assert saved["sha256"] == T.file_sha256(path)
    z = dict(np.load(path, allow_pickle=False))
    assert str(z["checkpoint_sha256"]) == last["checkpoint_sha256"]
    L = S.first_episodes(dict(np.load(S.LABELS / "s0_dev_labels.npz")), last["dev_episodes"])
    ep, ts = z["episode"], z["time"]
    np.testing.assert_array_equal(z["shard"], L["ep_shard"][ep])
    np.testing.assert_array_equal(z["slot"], L["ep_slot"][ep])
    np.testing.assert_array_equal(z["history_lengths"], L["ep_T"] + 1)
    sample = z["generated_p"]
    schedule, facts, roots = R.fork_panel(L, True)
    assert sorted(schedule.values()) == sorted(z["fork_index"])
    rows = [
        dict(
            index=i,
            **{
                k: torch.from_numpy(z["fork_" + k][j]).float()
                for k in ["previous", "p", "v", "mean", "sensed"]
            },
        )
        for j, i in enumerate(z["fork_index"])
    ]
    rescored = Q.alternative_report(reader, (rows, facts, roots), "cpu")
    assert rescored == report["engine_forks"]
    target, masks = Q.panels(L, ep, ts)
    result = Q.terrain(reader, torch.from_numpy(sample), torch.from_numpy(z["generated_v"]), "cpu")
    matched = {}
    for name, mask in masks.items():
        m = Q.measure(result == target, mask, ep)
        if name in report["place"]:
            assert m == report["place"][name]["ground_from_generated"], name
        matched[name] = m

    def header(r):
        return {
            k: r[k]
            for k in (
                "scope",
                "world_seed",
                "checkpoint_sha256",
                "encode_seconds",
                "elapsed_seconds",
                "peak_gpu_bytes",
                "peak_host_kib",
                "train_episodes",
                "dev_episodes",
                "frames",
                "sources",
            )
        }

    receipt = dict(
        initial=header(first),
        final=header(last),
        post_run_files=[k for k, v in A.evaluation_sources().items() if last["sources"][k] != v],
        checkpoint_reader_reloaded=True,
        sample_hash=saved["sha256"],
        smoke_replay_seconds=report["replay_seconds"],
        paired=report["paired_transitions"],
        eye=last["eye"],
        smoke_power=last["s1_3"]["power_status"],
        controls={k: v["accuracy"] for k, v in last["s1_3"]["power"].items()},
        blocker=last["s3_perception_blocker"]["status"],
        rescored_engine_forks=rescored,
        ground_readings=matched,
        repeated_results=["s1.1", "s1.2", "s1.3", "s1.4", "eye", "place", "movement", "reader_blocker"],
    )
    (here / "smoke.json").write_text(json.dumps(receipt, indent=1, allow_nan=False) + "\n")
    print("Repeat and held-out reader checks passed", receipt["post_run_files"])


if __name__ == "__main__":
    main()
