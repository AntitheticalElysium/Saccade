"""Summarize paired event reads, clustering the two draws by factual root."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DRAWS = ("40732", "40809")
PHASE_TARGET = {"ready": 1, "early_ready": 1, "terminal": 4, "pre_terminal": 4,
                "visible_death": 2, "maze_clear": 3, "resume": 0}


def value(name, obs):
    if name in PHASE_TARGET:
        return np.asarray(obs["phase"]) == PHASE_TARGET[name]
    if name.startswith("fruit_"):
        return np.asarray(obs["fruit_present"])
    if name.startswith("fright_"):
        return np.asarray(obs["fright"])
    if name == "pellet_play":
        return np.asarray(obs["pellet_board_accuracy"])
    raise ValueError(name)


def paired(x, y):
    delta = (y.astype(float) - x).mean(0)
    samples = np.random.default_rng(45076).integers(len(delta), size=(12000, len(delta)))
    return [float(delta.mean()), *np.quantile(delta[samples].mean(1), [.025, .975]).tolist()]


def reward_summary():
    data = json.loads((HERE / "reward_events.json").read_text())
    old, new = (data[tag]["events"] for tag in ("v2", "v4"))
    report = {}
    for name, before in old.items():
        after = new[name]
        identity = lambda rows: [(r["episode"], r["frame"], r["reward"]) for r in rows]
        assert identity(before) == identity(after)
        stats = dict(n=len(before), rewards=[r["reward"] for r in before])
        for kind in ("generated", "factual"):
            fitted = [np.array([[r[kind + "_argmax"] for r in rows]]) for rows in (before, after)]
            stats[kind] = [int(x.sum()) for x in fitted]
            stats[kind + "_diff"] = paired(*fitted)
            stats[kind + "_mean_probability"] = [float(np.mean([r[kind + "_p"] for r in rows]))
                                                 for rows in (before, after)]
        report[name] = stats
    (HERE / "reward_summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    v2, v4 = (json.loads((HERE / f"events_{tag}.json").read_text())["panels"] for tag in ("v2", "v4"))
    report = {}
    for name, before in v2.items():
        after = v4[name]
        assert before["rows"] == after["rows"]
        records = [arm["readout"] for arm in (before, after)]
        real = [value(name, r["factual"]) for r in records]
        guessed = [np.stack([value(name, r[draw]) for draw in DRAWS]) for r in records]
        stats = dict(roots=len(real[0]), factual=[float(x.mean()) for x in real],
                     sampled=[float(x.mean()) for x in guessed], counts=[x.sum(1).tolist() for x in guessed],
                     diff=paired(*guessed))
        if name in ("terminal", "pre_terminal"):
            done = [np.stack([r[draw]["done_prob"] for draw in DRAWS]) for r in records]
            stats["done_half_threshold"] = [np.sum(x >= .5, axis=1).tolist() for x in done]
            stats["done_mean_prob"] = [float(x.mean()) for x in done]
            stats["factual_done_mean_prob"] = [float(np.mean(r["factual"]["done_prob"])) for r in records]
        if name == "pellet_play":
            stats["visible_removals"] = sum(records[0]["factual"]["visible_removals"])
            stats["factual_removals_read"] = [sum(r["factual"]["removals_read"]) for r in records]
            stats["sampled_removals_read"] = [[sum(r[draw]["removals_read"]) for draw in DRAWS] for r in records]
        if name in ("ready", "early_ready", "terminal", "pre_terminal", "visible_death"):
            stats["factual_lives_accuracy"] = [float(np.mean(r["factual"]["lives_correct"])) for r in records]
            stats["sampled_lives_accuracy"] = [float(np.mean([r[d]["lives_correct"] for d in DRAWS])) for r in records]
        report[name] = stats
        print(name, json.dumps(stats))
    for children in (("ready", "early_ready"), ("terminal", "pre_terminal"), ("fruit_spawn", "fruit_absent"),
                     ("fright_onset", "fright_ordinary")):
        a, b = children
        if v2[a]["rows"] == v2[b]["rows"]:
            assert False, "events and controls unexpectedly share the target frame"
        if [x[0] for x in v2[a]["rows"]] != [x[0] for x in v2[b]["rows"]]:
            continue
        y = []
        for arms in (v2, v4):
            row = [np.stack([value(k, arms[k]["readout"][d]) for d in DRAWS]).astype(float) for k in children]
            y.append(row[0] - row[1])
        report[a + "_minus_" + b] = dict(means=[float(x.mean()) for x in y], diff=paired(*y))
        print(a + "_minus_" + b, report[a + "_minus_" + b])
    (HERE / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    reward_summary()
    main()
