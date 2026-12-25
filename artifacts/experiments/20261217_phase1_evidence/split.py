"""Account for the original residual on the same draws and quantify partial-identification limits."""

from .common import np, npz, info, K, report, name
from .effects import Cluster


def paired(u):
    n = len(u["t"])
    is_mistake = ~u["F_hit"]
    restored = u["AB_hit"] & is_mistake
    persist = ~u["AB_hit"] & is_mistake
    fail = ~u["AB_hit"]
    stale = u["F_old"]
    post = u["AB_old"]
    p_good = u["probe_actual"] == u["truth"]
    s_good = u["probe_last_sensor"] == u["truth"]
    c = Cluster(u["episode"], np.ones(n, bool), 10000)
    x = {}
    keep = p_good & s_good & (u["covered"] > 0)
    for tag, y in [
        ("all", np.ones(n, bool)),
        ("both_readable_and_supported", keep),
        ("stable_geometry", u["n_unclassified"] == 0),
        ("real_read_error", ~p_good),
    ]:
        if not y.any():
            continue
        stats = Cluster(u["episode"], y)
        masks = {
            "factual": is_mistake,
            "stale_factual": stale,
            "restored": restored,
            "restored_from_old": restored & stale,
            "never_correct": persist,
            "harm": fail & ~is_mistake,
            "error_AB": fail,
            "old_after": post,
            "same_old_after": stale & post,
            "old_became_nonold_error": stale & fail & ~post,
            "direct_still_wrong": persist & ~u["clear_hit"] & ~u["latest_hit"],
            "latest_and_clear_help": fail & u["clear_hit"] & u["latest_hit"],
            "new_class_error": fail & ~post,
            "first_right_final_wrong": u["AB_first"] & fail,
        }
        pairs = {}
        for k, v in masks.items():
            pairs[k] = dict(count=int(v[y].sum()), prob=stats.calc(v.mean(1)))
        x[tag] = pairs
    a = u["AB_hit"].mean(1) - u["F_hit"].mean(1)
    b = u["F_old"].mean(1) - u["AB_old"].mean(1)
    loss = is_mistake.mean(1)
    draws = np.random.default_rng(4117).integers(c.games, size=(5000, c.games))

    def score(v):
        return np.bincount(c.idx, weights=v)[draws].sum(1)

    x["net_gain_as_share_of_factual_error"] = dict(
        point=a.sum() / loss.sum(), ci95=np.quantile(score(a) / score(loss), [0.025, 0.975])
    )
    x["net_reduction_of_wrong_nonold"] = c.calc(a - b)
    # Per-condition means for the same sites, so the seed replication does not increase n games.
    status = {}
    for tag in ["F", "AB", "latest", "clear", "stale", "table", "table_AB", "whole_empty", "latest_pose"]:
        h = u[tag + "_hit"]
        status[tag] = dict(
            always_correct=int(h.all(1).sum()),
            intermittent=int((h.any(1) & ~h.all(1)).sum()),
            never=int((~h.any(1)).sum()),
            error_on_already_incorrect_sensors=int((~h[~p_good]).sum()),
            first_hit=u[tag + "_first"].mean(),
            same_as_sensor=int((u[tag + "_hard"][:, :K] == u["probe_actual"][:, None]).sum()),
            agrees_with_probe_when_probe_wrong=int(
                (u[tag + "_hard"][~p_good, :K] == u["probe_actual"][~p_good, None]).sum()
            ),
        )
    x["across_draws"] = status
    target = np.stack([u["old"], u["truth"]], axis=1)
    transition = {}
    for t in np.unique(target, axis=0):
        j = (target == t).all(1)
        if j.sum() < 5:
            continue
        key = "_to_".join(map(name, t))
        cl = Cluster(u["episode"], j)
        transition[key] = {
            k: cl.calc(u[k + "_hit"].mean(1), u["F_hit"].mean(1))
            for k in ["A", "B", "AB", "latest", "clear", "table"]
        }
        transition[key]["true_accuracy"] = cl.calc(p_good)
    x["transitions"] = transition
    # How much does one more change buy when the other pathway is already corrected?
    differences = {}
    for mark, ref in [
        ("AB", "A"),
        ("AB", "B"),
        ("latest", "AB"),
        ("AB", "latest_pose"),
        ("clear", "AB"),
        ("last_raw", "latest"),
        ("latest_pose", "F"),
        ("clear", "latest_pose"),
        ("table_AB", "clear"),
        ("latest_table", "latest_pose"),
    ]:
        differences[mark + "_minus_" + ref] = c.calc(u[mark + "_hit"].mean(1), u[ref + "_hit"].mean(1))
    x["successive"] = differences
    return x


def run():
    d = npz("raw")
    out = {}
    for k, r in enumerate(["primary", "separate"]):
        u = {name: y[d["second"] == k] for name, y in d.items()}
        out[r] = paired(u)
        info(r, out[r]["net_gain_as_share_of_factual_error"])
    report("split", out)


if __name__ == "__main__":
    run()
