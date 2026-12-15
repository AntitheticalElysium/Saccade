"""Episode-paired estimates for causal forks and generated-history probes."""

import sys
import numpy as np
from .metrics import ROOT, DELTA, SEEDS, eq, until, estimate, dump

ARMS = ("native", "address", "visual", "error", "mode", "delay", "inside")


def select(partial=False, extra=False):
    prefix = "extra" if extra else "roll"
    H = 15 if extra else 32
    paths = sorted(ROOT.glob(f"{prefix}_*.npz"))
    if not partial:
        assert len(paths) == (2 if extra else 6)
    if partial:
        paths = sorted((ROOT / "parts").glob(f"{prefix}_*.npz"))
    chunks = []
    for f in paths:
        k = dict(np.load(f))
        k["seed"] = np.full(len(k["h"]), int(f.stem.split("_")[1]))
        k["panel"] = np.full(len(k["h"]), f.stem.split("_")[2])
        chunks.append(k)
    raw = {k: np.concatenate([q[k] for q in chunks]) for k in chunks[0]}
    idx = np.lexsort(tuple(raw[k] for k in ("h", "seed", "episode"))).reshape(-1, H)
    assert (raw["h"][idx] == np.arange(1, H + 1)).all()
    assert (raw["episode"][idx] == raw["episode"][idx[:, 0], None]).all()
    assert (raw["seed"][idx] == raw["seed"][idx[:, 0], None]).all()
    if not partial:
        assert len(idx) == (384 if extra else 128)
        assert len(set(raw["episode"])) == len(idx) // 2
        assert (raw["seed"][idx[:, 0]].reshape(-1, 2) == SEEDS).all()
    return {k: v[idx] for k, v in raw.items()}


def field(x, arm, H):
    true = x["actual"][:, :H]

    def val(k):
        return x[arm + "_" + k][:, :H]

    def at(k):
        return x[k][:, :H]

    act = val("step")
    same = eq(act, true)
    correct = eq(val("pose"), at("real_pos"))
    t = DELTA[val("tok")]
    c = DELTA[val("cls")]
    both = eq(t, act) & eq(c, act)
    reliable = val("conf") & ~eq(t, act)

    def approx(y):
        return eq(y.sum(1), act.sum(1))

    target = at("r").sum(1)
    pred = (val("mean") * until(val("stop"))).sum(1)
    sample = (val("reward") * until(val("stop"))).sum(1)
    all_steps = np.ones_like(same)
    one = np.ones(len(same))
    out = {}

    def add(name, v, w=one):
        out[name] = (v, w)

    add("address_game", correct[:, -1])
    add("image_game", eq(t.sum(1), true.sum(1)) & eq(c.sum(1), true.sum(1)))
    add("faithful_end", approx(t) & approx(c))
    add("correct_steps", same, all_steps)
    add("no_departure", same.all(1))
    add("faithful_step", both, all_steps)
    add("unbroken", both.all(1))
    add("confident_conflicts", reliable, all_steps)
    add("any_strong", reliable.any(1))
    add("rgb", val("rgb"), all_steps)
    add("tile", val("actual_correct") / 63.0, all_steps)
    add("historic_tile", val("archive_correct") / at("archive").clip(min=1), at("archive"))
    add("historic_rgb", val("archive_mse") / at("archive").clip(min=1), at("archive"))
    # Newly seen cells were logged only for full-path methods, not the sparse first-conflict forks.
    if arm + "_unseen_hit" in x:
        add("unseen_tile", val("unseen_hit") / at("unseen").clip(min=1), at("unseen"))
    add("return_absolute", abs(pred - target))
    add("return_bias", pred - target)
    add("sampled_absolute", abs(sample - target))
    add("sampled_bias", sample - target)
    add("expected", pred)
    add("nll", val("nll"), all_steps)
    add("event_nll", val("nll"), at("r") != 0)
    add("terminated", val("stop").any(1))
    post = (at("trigger").cumsum(1) - at("trigger").astype(int)) > 0
    add("later_nll", val("nll"), post)
    add("later_rgb", val("rgb"), post)
    add("post_reward", abs(((val("mean") - at("r")) * post).sum(1)), post.any(1))
    return out


def summaries(x, H):
    episodes = x["episode"][:, 0]
    out = {}

    def pick(k):
        return x[k][:, :H]

    strong = pick("trigger").any(1)
    through = until(pick("native_stop"))
    happened = (pick("trigger") & through).any(1)
    truth = pick("actual")
    choose = pick("native_step")
    assert (pick("trigger").sum(1) <= 1).all()
    for kind in ("visual", "address"):
        for k in ("step", "tok", "cls", "rgb", "fix", "nll", "stop", "reward"):
            before = ~pick("trigger_seen")
            assert np.array_equal(pick("native_" + k)[before], pick(kind + "_" + k)[before])
    assert np.array_equal(pick("native_rgb")[pick("trigger")], pick("address_rgb")[pick("trigger")])
    assert np.array_equal(pick("native_rgb")[:, 0], pick("error_rgb")[:, 0])
    cases = {k: field(x, k, H) for k in ARMS}

    def tables(group, subset):
        r = {}
        ep = episodes[subset]
        for test, ref in group:
            z = {}
            for k, (y, m) in cases[test].items():
                b = cases[ref][k][0]
                v = estimate(ep, y[subset], m[subset], b[subset], k in ("rgb", "historic_rgb", "later_rgb"))
                if v is not None:
                    z[k] = v
            r[test + "_" + ref] = z
        return r

    all_pairs = [(a, "native") for a in ARMS if a != "native"] + [
        ("inside", "mode"),
        ("inside", "delay"),
        ("delay", "mode"),
    ]
    out["all"] = tables(all_pairs, np.ones(len(episodes), bool))
    out["interventions"] = dict(
        n=int(strong.sum()),
        games=len(set(episodes[strong])),
        through=int(happened.sum()),
        shifts=int((pick("trigger") & ~eq(choose, truth)).sum()),
        after_path_left=int((pick("trigger") & ~until(~eq(choose, truth))).sum()),
    )
    for k, s in [("exposed", strong), ("through", happened)]:
        if s.any():
            out[k] = tables([("address", "native"), ("visual", "native")], s)
    for label, subset in [(str(s), x["seed"][:, 0] == s) for s in SEEDS] + [
        ("dev", x["panel"][:, 0] != "replicate")
    ]:
        if subset.any():
            out[label] = tables([("inside", "native"), ("error", "native"), ("inside", "delay")], subset)
    command = pick("action")
    active = (command > 0) & (command <= 4)
    known = until(~eq(choose, truth))
    actual_camera = DELTA[pick("native_tok")]
    actual_class = DELTA[pick("native_cls")]
    reliable = eq(actual_camera, actual_class) & pick("native_conf")
    info = {}
    for name, goal, sel in [
        ("real_before_first_miss", truth, active & known),
        ("game_all", truth, active),
        ("what_camera_draws", actual_camera, active & reliable),
        ("chosen_by_prior", choose, active),
    ]:
        table = {}
        for j in range(38):
            z = pick("prob")[:, :, j]
            table[str(j)] = dict(
                acc=estimate(episodes, (z > 0.5) == goal.any(-1), sel),
                blocked=estimate(episodes, z <= 0.5, sel & ~goal.any(-1)),
                move=estimate(episodes, z > 0.5, sel & goal.any(-1)),
            )
        for key, v in dict(
            six=pick("six_on_native"),
            mode=pick("mode_on_native"),
            chosen=choose,
            vision=actual_camera,
            **{f"camera{i}": DELTA[pick("blind_cam")[:, :, i]] for i in range(4)},
        ).items():
            table[key] = dict(
                acc=estimate(episodes, eq(v, goal), sel),
                blocked=estimate(episodes, eq(v, goal), sel & ~goal.any(-1)),
                move=estimate(episodes, eq(v, goal), sel & goal.any(-1)),
            )
        info[name] = table
    out["readouts"] = info
    out["mean_true_return"] = float(pick("r").sum(1).mean())
    return out


def main():
    partial = "--partial" in sys.argv
    extra = "extra" in sys.argv
    x = select(partial, extra)
    results = {h: summaries(x, h) for h in ([15] if extra else [15, 32])}
    print("trajectories", len(x["h"]))
    for h, o in results.items():
        print(h, o["interventions"])
        for k in ["address", "visual", "error", "mode", "delay", "inside"]:
            r = o["all"][k + "_native"]
            print(
                k,
                np.round(
                    [
                        r[f]["mean"]
                        for f in ("faithful_end", "address_game", "historic_tile", "return_absolute", "nll")
                    ],
                    4,
                ),
            )
        print(
            "native",
            np.round(
                [
                    r[f]["ref"]
                    for f in ("faithful_end", "address_game", "historic_tile", "return_absolute", "nll")
                ],
                4,
            ),
        )
    if not partial:
        dump("confirmation" if extra else "trajectories", results)


if __name__ == "__main__":
    main()
