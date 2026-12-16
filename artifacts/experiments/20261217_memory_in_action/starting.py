"""Same multiset of initial commands in the three proposal systems. Estimate how much the first decision changes."""

from .core import restore, measure, write, np, log
from .dataset import branch


def main():
    tags = ["q", "autoregressive", "scramble"]
    heads = ["sight", "store"]
    saved = {tag: restore("seq_" + tag) for tag in tags}
    i = np.arange(len(saved["q"]["ep"]))
    first = restore("devq_plans")["plans"][:, :, 0]
    e = saved["q"]["ep"]
    selectors = {}
    v = {}
    for tag in tags:
        t = branch("dev", tag)
        np.testing.assert_array_equal(t["plans"][:, :, 0].numpy(), first)
        np.testing.assert_array_equal(e, t["rows"][:, 0].numpy())
        hist = saved[tag]
        r = t["r"].numpy()[:, :, 0]
        v[tag] = dict(
            first=r,
            pay=hist["pay"],
            risks=t["death"].numpy(),
            bonus=t["bonus"].numpy(),
            negative=t["penalty"].numpy(),
        )
        for key in heads:
            a = hist[key].argmax(2)
            selectors[tag, key] = first[i, a]
    for tag in tags[1:]:
        np.testing.assert_array_equal(v["q"]["first"], v[tag]["first"])
    out = {}
    for key in heads:
        for baseline in ["q", "scramble"]:
            group = "autoregressive"
            a = selectors[group, key]
            b = selectors[baseline, key]
            results = {"changes": measure(e, (a != b).mean(0))}
            for metric in v[group]:

                def forecast(tag):
                    s = saved[tag][key].argmax(2)
                    return v[tag][metric][i, s].mean(0)

                results[metric] = measure(e, forecast(group), y=forecast(baseline))
            for arrival in tags:

                def evaluate(f):
                    possible = first[None] == f[..., None]
                    # Identical policy over eligible continuations for both first commands.
                    assert possible.any(2).all()
                    score = saved[arrival][key]
                    p1 = np.where(possible, score, -np.inf).argmax(2)
                    values = v[arrival]["pay"]
                    return values[i, p1].mean(0)

                results["common_" + arrival] = measure(e, evaluate(a), y=evaluate(b))
            out[key + "_vs_" + baseline] = results
            log(key, baseline, results["first"], results["pay"])
    write("starting", out)


if __name__ == "__main__":
    main()
