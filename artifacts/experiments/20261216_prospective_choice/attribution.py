"""Which prospective sensory value helps? Would the advantage survive giving everyone the same follow-through?"""

from .lab import np, torch, data, write, OUT, measure, save
from .decide import SEEDS, Planner, predict, dataset
from .judge import metric
from .engine import load
import sys


def forecast():
    d = dataset("dev", truth=False)
    reference = data("dev_scores")["address"]
    rows = {}
    nets = []
    for seed in SEEDS:
        net = Planner("address")
        net.load_state_dict(
            torch.load(OUT / f"fit_address_{seed}.pt", map_location="cpu", weights_only=True)["state"]
        )
        nets.append(net)
    for name, sub in [("intact", []), ("travel", [0]), ("contact", [1]), ("both", [0, 1])]:
        for swap in [False, True] if sub else [False]:
            v = d["target"].clone()
            m = d["match"].clone()
            x = torch.arange(8) ^ 1
            for i in sub:
                if swap:
                    valid = m[:, :, i] & m[:, x, i]
                    v[:, :, i] = torch.where(valid[..., None], v[:, x, i], v[:, :, i])
                else:
                    m[:, :, i] = False
            result = np.stack([predict(net, {**d, "target": v, "match": m})[:, :, 0].numpy() for net in nets])
            if not sub:
                np.testing.assert_allclose(result, reference, atol=1e-5)
            rows[name + ("_swap" if swap else "")] = result
    save("intervened", **rows)


def results():
    d = data("dev_scores")
    u = data("intervened")
    g = load("dev")
    choices = d["CTRL"][:, 0]
    e, t, c = d["rows"].T
    ret = (g["reward"] * ((g["dead"].cumsum(-1) - g["dead"]) == 0) * (0.997 ** np.arange(5))).sum(-1)
    np.testing.assert_allclose(ret.mean(2), d["total"])
    left, right = ret[:, :, :8].mean(2), ret[:, :, 8:].mean(2)
    v = {k: metric(score, d) for k, score in u.items()}
    prob = {k: d[k] for k in ("address", "visible", "query", "current")}
    prob.update({"passive_" + k: z for k, z in data("passive_dev").items()})
    info = {}
    pref = {}
    for arm, s in prob.items():
        pick = s.argmax(-1)
        ok = choices[None, None, :] == choices[pick, None]

        def common(scores, answer):
            best = np.where(ok, scores, -np.inf).argmax(2)
            return answer[np.arange(len(e)), best]

        pref[arm] = dict(
            fixed=common(s, d["total"]),
            uniform=(ok * d["total"][None]).sum(-1) / ok.sum(-1),
            visible=common(d["visible"], d["total"]),
            best=(common(left, right) + common(right, left)) / 2,
        )
    for name, mask in [
        ("ordinary", c == 0),
        ("extra", c == 1),
        ("older", (c == 0) & (d["ages"] > 8).any(1)),
        ("nonarchived", (c == 0) & ~(d["ages"] > 8).any(1)),
    ]:
        effect = {k: measure(e, v["intact"]["total"].mean(0), mask, w["total"].mean(0)) for k, w in v.items()}
        suffix = {}
        for a, b in [("address", "visible"), ("query", "visible"), ("passive_true", "passive_visible")]:
            one = choices[prob[a].argmax(2)]
            two = choices[prob[b].argmax(2)]
            diff = pref[a]["fixed"] - pref[b]["fixed"]
            suffix[a] = {k: measure(e, xx.mean(0), mask, pref[b][k].mean(0)) for k, xx in pref[a].items()}
            suffix[a]["changed"] = measure(e, (one != two).mean(0), mask)
            suffix[a]["samefirst"] = measure(e, (diff * (one == two)).mean(0), mask)
        info[name] = dict(removals=effect, first=suffix)
    write("attribution", info)
    print(info["ordinary"]["first"]["address"])
    print({k: v["difference"] for k, v in info["ordinary"]["removals"].items()})


if __name__ == "__main__":
    if "--report" not in sys.argv:
        forecast()
    results()
