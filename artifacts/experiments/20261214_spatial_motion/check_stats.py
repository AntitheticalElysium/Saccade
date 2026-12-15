"""Cross-check integrated scores against previously published 32-step results, before opening new panels."""

import json, numpy as np
from .stats import ROOT, ARMS, SEEDS, PANELS, result, dump


def main():
    old = ROOT.parents[1] / "20261212_shared_dream_motion" / "run"
    checks = json.load(open(old / "trajectory.json"))
    data = {}
    for seed in SEEDS:
        for panel in PANELS:
            with np.load(old / f"dream_{seed}_{panel}_visual_none.npz") as a:
                take = a["policy"] == "sample"

                def add(k, x):
                    data.setdefault(k, []).append(x[take])

                for k in ["h", "step", "episode", "policy", "ended"]:
                    add(k, a[k])
                add("seed", np.full(len(take), seed))
                add("driver", np.char.add(a["driver"], a["draw"].astype(str)))
                for k, x in [
                    ("actual", "actual_step"),
                    ("valid", "judge_valid"),
                    ("pose", "pose_match"),
                    ("path", "trajectory_match"),
                ]:
                    add(k, a[x])
                for arm, v in zip(ARMS, ["none", "none", "visual"]):
                    for k, x in [("tok", "camera_t"), ("cls", "camera_c"), ("rgb", "rgb"), ("conf", "conf")]:
                        add(arm + "_" + k, a["ridge_" + v + "_" + x])
    data = {k: np.concatenate(v) for k, v in data.items()}
    answer = result(data, 32, "sample", False)
    target = checks["combined/sample/ridge"]
    fields = {}
    for k, v in [
        ("both_end", "both_end"),
        ("token_perfect", "perfect_path"),
        ("terrain_camera", "terrain_correct"),
        ("eye_camera", "correct"),
        ("confident", "valid_correct"),
    ]:
        x = answer[k]
        y = target[v]
        fields[k] = {"recomputed": [x["means"][0], x["means"][2]], "previous": [y["b"], y["a"]]}
        assert fields[k]["recomputed"] == fields[k]["previous"]
    assert answer["both_end"]["counts"][0] == 512
    assert answer["both_end"]["spatial_native"] == [0.0, 0.0, 0.0]
    print(fields)
    dump(ROOT / "judge_check.json", fields)


if __name__ == "__main__":
    main()
