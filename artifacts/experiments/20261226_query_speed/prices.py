"""Print compact comparisons of the instrumented real updates."""

from records import D, np, sys, save, bootstrap, ci
import json


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def scores(item):
    s = item["steps"]
    skip = item["options"]["skip"]
    return np.array([x["seconds"] * 64 / x["steps"] for x in s[skip:]])


def summaries(name, save_result=False, verbose=False):
    raw = read(name)
    base = raw[0]
    b = scores(base)
    out = dict(world=base["world"], start=base["checkpoint"], shape=base["options"]["steps"], n=len(b), runs=[])
    print(name, out["world"], out["start"], out["shape"], len(b))
    for run in raw:
        v = scores(run)
        assert len(v) == len(b)
        for x, y in zip(run["steps"], base["steps"], strict=True):
            for k in ["draw", "action", "history", "reward_seq", "rng", "lessons", "u"]:
                assert x[k] == y[k], k
        bs = base["steps"]
        s = run["steps"]
        groups = min(len(v), 10)
        blocks = np.array([[b[i].sum(), v[i].sum()] for i in np.array_split(np.arange(len(v)), groups)])
        z = bootstrap(groups) @ blocks
        timing = ci(1 - z[:, 1] / z[:, 0])
        pct = np.percentile(v, [10, 50, 90])
        score = dict(
            mode=run["view"],
            ms=v.mean() * 1000,
            ratio=v.mean() / b.mean(),
            paired_saving=timing,
            blocks=groups,
            peak=max(x["peak"] for x in s),
            reserved=max(x["reserved"] for x in s),
            p=pct,
            g1=np.mean([x["g1"] for x in s]),
            cmd_nll=np.mean([x.get("cmd_nll", 0) for x in s]),
            eye=run["served"],
            different_gaze_steps=sum(int(x["gaze"] != y["gaze"]) for x, y in zip(s, bs)),
            resets=sum(y["fix"] for y in s),
            labels=s[-1]["labels"] - s[0]["labels"],
            cold=s[0]["seconds"],
        )
        out["runs"].append(score)
        print(
            "  ",
            run["view"],
            round(v.mean(), 4),
            "seconds",
            np.round(timing, 3),
            "peak %.3f" % score["peak"],
            "reserved %.3f" % score["reserved"],
            "g1 %.8f nll %.5f diff looks %d" % (score["g1"], score["cmd_nll"], score["different_gaze_steps"]),
        )
        if verbose:
            print("    regions in ms including children")
            for label, y in run.get("profile", {}).items():
                if y > 0.002:
                    print("    ", label, round(1000 * y, 2))
            if s[0].get("compare"):
                for label in [
                    "coarse",
                    "fine",
                    "light",
                    "commands",
                    "cache",
                    "record",
                    "grads_world.place",
                    "grads_world.denoiser",
                    "grads_motor.asks",
                    "stored",
                    "params_world.place",
                ]:
                    if label in s[0]["compare"]:
                        print(
                            "    ",
                            label,
                            *[("%.7f" % r["compare"][label]["rel"], r["compare"][label]["arg"]) for r in [s[0], s[-1]]],
                        )
    if save_result:
        save(name + "_price", out)
    return out


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            summaries(arg, "--save" in sys.argv, "--profile" in sys.argv)
