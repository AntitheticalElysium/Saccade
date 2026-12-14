"""Short decision tables alongside the per-seed benchmark output."""

import json

from .common import HERE, OUT
from .tables import entry, md


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def percent(value):
    return f"{100 * value:.1f}%"


def movement(summary):
    rows = []
    for writer in ("ridge", "mub_min"):
        x = summary[f"combined/sample/{writer}"]
        for label, key in [
            ("Step, peripheral features", "correct"),
            ("Step, terrain logits", "terrain_correct"),
            ("Step, both confident", "valid_correct"),
            ("Steps departing from recorded movement", "disagree_shift"),
            ("Cumulative endpoint, both readers", "both_end"),
            ("No camera disagreement in 32 steps", "perfect_path"),
            ("Through first sampled termination", "pruned_step"),
        ]:
            q = x[key]
            rows.append([writer, label, percent(q["b"]), percent(q["a"]), entry(q)])
    return md(["Writer", "Commit agreement", "Native", "Corrected", "Change in pp"], rows)


def comparisons(pooled):
    rows = []
    for group, title in [
        ("own/ordinary", "Ordinary DEV"),
        ("own/load", "Higher-load DEV"),
        ("own/replicate", "Highest-load monitor"),
        ("fixed/replicate", "Fixed slow worlds"),
    ]:
        for policy in ("sample", "native_sample", "record", "engine"):
            x = pooled.get(group + "/" + policy)
            if x is None:
                continue
            c = x["writer"]["known"]
            rows.append(
                [
                    title,
                    policy,
                    c["count"],
                    percent(c["b"]),
                    percent(c["a"]),
                    entry(c),
                    entry(x["native_writer"]["known"]),
                    entry(x["interaction"]["known"]),
                ]
            )
    return md(
        [
            "Cohort",
            "Source",
            "Scored occurrences",
            "Ridge",
            "Compact",
            "Gap, pp",
            "Gap without cue",
            "Change in gap",
        ],
        rows,
    )


def swaps(cross):
    rows = []
    for w in ("ridge", "mub_min"):
        for s in ("73034", "94673"):
            name = w + "_" + s
            if name not in cross:
                continue
            z = cross[name]["sample/recalled"]
            rows.append(
                [w, s, percent(z["new"]["b"]), percent(z["new"]["a"]), entry(z["new"]), entry(z["change"])]
            )
    return md(["Fixed slow world", "Seed", "Ridge memory", "Compact memory", "Gap, pp", "Change in gap"], rows)


def outcomes(pooled):
    rows = []
    for pol in ("sample", "record", "engine"):
        for metric in [
            "camera",
            "agreement_unconditional",
            "terrain_archive",
            "pixels",
            "archive_rgb",
            "mob_rgb",
            "appeared_rgb",
            "vanished_rgb",
            "new_rgb",
            "fine",
            "reward",
            "change_factual",
        ]:
            v = pooled[pol + "/all"].get(metric)
            if v is None or not v["compact_vs_ridge"]:
                continue
            rows.append(
                [
                    pol,
                    metric,
                    v["compact_vs_ridge"]["count"],
                    entry(v["ridge_effect"]),
                    entry(v["compact_effect"]),
                    entry(v["compact_vs_ridge"]),
                ]
            )
    return md(
        [
            "Source",
            "Outcome",
            "Count",
            "Cue effect on ridge",
            "Cue effect on compact",
            "Compact vs ridge with cue",
        ],
        rows,
    )


def divergence(autonomous):
    rows = []
    for w in ("ridge", "mub_min", "both"):
        v = autonomous["combined/" + w]
        for k in (
            "both_readers_end",
            "visual_consistency",
            "endpoint16",
            "end_pose",
            "exact_path",
            "ended",
            "actual_pixel",
        ):
            m = v[k]
            fmt = percent if k != "actual_pixel" else lambda x: f"{x:.4f}"
            rows.append([w, k, fmt(m["b"]), fmt(m["a"]), entry(m)])
    return md(["Writer", "Measure", "Native", "Corrected", "Paired difference"], rows)


def main():
    parts = [
        "# Paired decision tables",
        "Each 95% interval resamples entire episodes. All repeated draws and continuation seeds for an episode move together. The two continuation seeds began from one pretrained backbone. These intervals describe the sampled episodes, with training-seed uncertainty addressed separately by the per-seed rows in [the detailed benchmarks](BENCHMARKS.md).",
        "## Scene motion on the same sampled trajectories",
        movement(read("trajectory")),
        "The camera rows use the displacement integrated by the place memory as the reference. For an endpoint, each visual reader accumulates its own estimated displacements over the full 32 steps. Both must end at the memory address. Steps departing from the recording are a subset of the sampled paths. These are measures of internal consistency.",
        "## Archived terrain by source of movement",
        comparisons(read("pooled")),
        "The first two numeric columns are terrain classification accuracy after the cue. Each gap compares compact with ridge in percentage points. The change in gap subtracts the native gap from the conditioned gap. The earlier terrain is the last real observation before the branch. The compared arms always see the same scoring locations.",
        "## Frozen backbone, only the bank swapped",
        swaps(read("slow_control")),
        "Each row holds perception, the denoiser, visual-motion coefficients, gaze head, terrain probe and motor prior fixed. Each writer supplies a movement tape once. Different rows can have different source movements.",
        "## Each world generates its own path",
        divergence(read("own_path")),
        "Use draw zero of the native and corrected self-fed runs with aligned commands and random draws. Their paths can diverge. End pose and exact path compare to the recording. Actual pixel is the relative change in raw replay error against the recorded video, including divergent positions. Each other entry is a difference in percentage points.",
        "## Pooled quality and dynamic changes",
        outcomes(read("overall")["own"]),
        "Camera, unconditional agreement, archived terrain and changed-cell accuracy are percentage-point differences. All other deltas are relative error or negative log likelihood in percent. For sample rows the pixel comparisons use common poses matching the recorded position and reward uses a matching path prefix. The engine and record controls also have true pixels after divergent commands or failed camera registration. Counts include the same roots revisited under multiple policies or seeds. Sample and record include all three cohorts. Engine uses only the two higher-load cohorts.",
        "In the cohort tables, sample uses the corrected motion-generating world, native_sample uses the original, record supplies recorded movement, and engine supplies executed movement from the alternative command sequence.",
    ]
    (HERE / "DECISION.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
