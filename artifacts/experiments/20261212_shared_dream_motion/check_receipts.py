"""Independently check a completed sweep using sums and direct branch reconstruction."""

import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "run"


def check(path, paired, screen_episodes):
    name = path.stem
    panel = name.split("_")[2]
    fixed = "_slow_" in name
    out = {}
    with np.load(path) as data:
        d = {k: data[k] for k in data.files}
    expected = {"sample": 2 if fixed else 4, "native_sample": 2, "record": 2}
    if not fixed and panel != "ordinary":
        expected["engine"] = 2
    episodes = np.unique(d["episode"])
    assert len(episodes) == (32 if panel == "ordinary" else 16)
    assert not screen_episodes.intersection(episodes)
    assert set(np.unique(d["policy"])) == set(expected)
    assert all(
        d[writer + "_" + kind + "_evaluated"].all()
        for writer in ("ridge", "mub_min")
        for kind in ("none", "visual")
    )
    for policy, repeats in expected.items():
        choose = d["policy"] == policy
        active = choose & d["judge_valid"]
        assert choose.sum() == repeats * 32 * len(episodes)
        assert all((choose & (d["driver"] == who)).sum() == choose.sum() // 2 for who in ("ridge", "mub_min"))
        references = d["archive"][active].sum()
        known = lambda k: float(d[k + "_correct_known"][active].sum()) / references
        result = paired[policy + "/all/mub_min_visual-vs-ridge_visual"]["known_terrain"]
        effect = 100 * (known("mub_min_visual") - known("ridge_visual"))
        native = 100 * (known("mub_min_none") - known("ridge_none"))
        np.testing.assert_allclose(effect, result["delta"], atol=1e-9)
        np.testing.assert_allclose(
            effect - native, paired[policy + "/all/interaction"]["known_terrain"]["delta"], atol=1e-9
        )
        same = active & d["pose_match"]
        ratio = float(
            d["mub_min_visual_rgb"][same].astype(float).sum() / d["ridge_visual_rgb"][same].astype(float).sum()
        )
        np.testing.assert_allclose(
            100 * (ratio - 1), paired[policy + "/all/mub_min_visual-vs-ridge_visual"]["pixel"]["delta"], atol=1e-8
        )
        # The engine branch must terminate by the exact first engine end, then stay excluded.
        if policy == "engine":
            records = json.loads((OUT / "engine_forks.json").read_text())
            for row in records:
                if row["panel"] != panel:
                    continue
                ix = choose & (d["episode"] == row["episode"])
                assert np.array_equal(d["judge_valid"][ix], d["h"][ix] <= row["valid"])
        out[policy] = dict(
            usable=int(active.sum()),
            paired=int(same.sum()),
            archived=int(references),
            compact_minus_ridge_pp=effect,
            interaction_pp=effect - native,
        )
    return out


def main():
    paired = json.loads((OUT / "paired.json").read_text())
    screen = {x["ep"] for x in json.loads((OUT / "screen_roots.json").read_text())}
    report = {
        p.stem: check(p, paired[p.stem], screen) for p in sorted(OUT.glob("dream_*.npz")) if p.stem in paired
    }
    (OUT / "direct_sums.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "Paired archive effects, interactions, image ratios, exclusions and branch counts verified across",
        len(report),
        "files.",
    )


if __name__ == "__main__":
    main()
