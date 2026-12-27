"""Episode-level effects on the same real simulator seeds. No simulator module or GPU needed."""

import sys, ast, json
from pathlib import Path
import numpy as np
from live_scores import stats, estimate
from paired import bootstrap

P = Path(__file__).resolve().parent


def names():
    lib = Path(sys.prefix) / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    spec = lib / "craftax/craftax_classic/constants.py"
    cls = next(
        x for x in ast.parse(spec.read_text()).body if isinstance(x, ast.ClassDef) and x.name == "Achievement"
    )
    names = {ast.literal_eval(a.value): a.targets[0].id.lower() for a in cls.body if isinstance(a, ast.Assign)}
    assert set(names) == set(range(22)) and names[8] == "defeat_zombie"
    return [names[j] for j in range(len(names))]


def load(tag, arm, batches, n=16):
    path = P / "run" / tag / f"classic_{n}"
    fields = {}
    origin = set()
    for b in range(batches):
        with np.load(path / f"{arm}_{b}.npz") as z:
            origin.add(str(z["parent"]))
            assert int(z["seed"]) == b
            sample = stats(z)
            sample["milestones"] = (z["valid"][..., None] & z["ach"]).any(1).astype(float)
            assert np.array_equal(sample["milestones"].sum(1), sample["unlocks"])
            sample["net_health"] = sample["reward"] - sample["unlocks"]
            sample["negative_steps"] = ((z["reward"] < 0) & z["valid"]).sum(1)
            sample["commands"] = z["action"]
            sample["valid"] = z["valid"]
            for key, val in sample.items():
                fields.setdefault(key, []).append(val)
    assert len(origin) == 1
    return {k: np.concatenate(v) for k, v in fields.items()}, origin.pop()


def read(tags, batches, probes=True):
    controls = ["packed_predictive", "carry_predictive", "split_predictive", "late_predictive"]
    ablations = ["carry_direct", "carry_all", "carry_recent", "carry_thinned", "packed_direct"]
    rows = {}
    divergence = {}
    pairs = [(controls[1], controls[0]), (controls[2], controls[3])]
    if probes:
        pairs.extend([(f"{a.split('_')[0]}_predictive", a) for a in ablations])
        pairs.extend([("carry_recent", "carry_thinned"), ("carry_direct", "carry_all")])
    ids = np.arange(batches * 16)
    cases = names()
    for tag in tags:
        source = set()
        choice = {}
        for arm in controls + (ablations if probes else []):
            data, key = load(tag, arm, batches)
            choice[arm] = [data.pop("commands"), data.pop("valid")]
            source.add(key)
            rows.setdefault(arm, []).append(data)
        assert len(source) == 1
        for a, b in pairs:
            same = choice[a][1] & choice[b][1]
            split = (choice[a][0] != choice[b][0]) & same
            diff = np.where(split.any(1), split.argmax(1), 256)
            divergence.setdefault((a, b), []).append(diff)
    scores = {a: {k: np.mean([q[k] for q in agents], 0) for k in agents[0]} for a, agents in rows.items()}

    def reduce(roll):
        valid = [k for k in roll if k != "milestones"]
        table = dict(zip(valid, estimate([roll[k] for k in valid], ids)))
        matrix = roll["milestones"]
        table["achievements"] = dict(zip(cases, estimate(matrix.T, ids)))
        table["band_over_22"] = np.quantile(
            np.max(abs(bootstrap(len(ids)) @ matrix / len(ids) - matrix.mean(0)), axis=1), 0.95
        )
        return table

    out = dict(agents=tags, starts=len(ids), arms={a: reduce(d) for a, d in scores.items()}, effects={})
    for a, b in pairs:
        effect = reduce({k: v - scores[b][k] for k, v in scores[a].items()})
        crossings = np.stack(divergence[a, b])
        effect["different_command_by"] = {
            str(t): estimate([(crossings < t).mean(0)], ids)[0] for t in [1, 8, 32, 65, 128, 256]
        }
        out["effects"][a + "_minus_" + b] = effect
        print(
            a,
            b,
            "reward",
            np.round(effect["reward"], 4),
            "diverge by end",
            np.round(effect["different_command_by"]["256"], 3),
        )
    expert = json.loads((P / "teacher_256.json").read_text())
    for eps, ref in expert["rows"].items():
        out["arms"]["carry_predictive"]["versus_expert_" + eps] = estimate(
            [scores["carry_predictive"]["reward"] - np.array(ref["reward"])[: len(ids)]], ids
        )[0]
    title = "pooled" if len(tags) > 1 else tags[0]
    flavor = "dependence" if probes else "achievements"
    (P / f"{title}_{flavor}_{len(ids)}.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        print(names())
    else:
        read(sys.argv[1].split(","), int(sys.argv[2]), "short" not in sys.argv[3:])
