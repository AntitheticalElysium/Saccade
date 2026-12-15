"""Compare two optimizer forks paired by TRAIN seed and sharing the entire DEV tape."""
import json
from pathlib import Path
import numpy as np


def summarize():
    folder=Path(__file__).parent/"run/trained_memory"
    reports=[json.loads((d/"report_acquired100.json").read_text()) for d in (folder,folder/"seed2")]
    combined={}
    for name,group,contrast in (
        ("percept_common","metrics","common_target_fast_vs_native"),
        ("percept_own","metrics","fast_vs_native"),
        ("coarse_common","metrics","common_target_fast_vs_native"),
        ("archive_common","metrics","common_target_fast_vs_native"),
        ("shifted_common","metrics","common_target_fast_vs_native"),
        ("genuine_new_common","metrics","common_target_fast_vs_native"),
        ("lighting_common","metrics","common_target_fast_vs_native"),
        ("pixel_prediction","grounded","fast_vs_native"),
        ("glimpse_reconstruction","grounded","fast_vs_native"),
        ("reward_one","grounded","fast_vs_native"),
        ("reward_one_to_eight","grounded","fast_vs_native"),
    ):
        field={"percept_common":"full","percept_own":"full","coarse_common":"physical",
               "archive_common":"archived","shifted_common":"archived_shifted","genuine_new_common":"new",
               "lighting_common":"lighting","pixel_prediction":"tsp","glimpse_reconstruction":"rec",
               "reward_one":"reward_forecast_1","reward_one_to_eight":"reward_forecast"}[name]
        values=[r[group][field][contrast] for r in reports]
        combined[name]={"seed_a_pct_ci":values[0],"seed_b_pct_ci":values[1],"geometric_mean_pct":
                        float(100*np.expm1(np.log1p(np.array([v[0] for v in values])/100).mean()))}
    output={"train_seeds":[61087,80963],"dev_episodes":reports[0]["episodes"],
            "per_seed_episode_intervals_only":True,"metrics":combined,
            "timing":[{arm:r[arm] for arm in ("native","fast")} for r in reports]}
    path=folder/"paired_seeds.json"
    path.write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output,indent=2))


if __name__=="__main__":
    summarize()
