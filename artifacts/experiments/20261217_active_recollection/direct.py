"""Entropy-matched and scene-identity controls for the motor bonus."""

from .core import np, load, se, write, log, save
from .eye_grade import trials


def entropy(q):
    return -(q * np.log(q.clip(1e-300))).sum(1)


def sharpen(x, y):
    goal = entropy(y)
    base = np.log(x.clip(1e-150))
    lo = np.zeros(len(x))
    hi = lo + 1e3
    for _ in range(42):
        mid = (lo + hi) / 2
        u = mid[:, None] * (base - base.max(1, keepdims=True))
        out = np.exp(u)
        out /= out.sum(1, keepdims=True)
        z = entropy(out) > goal
        lo = np.where(z, mid, lo)
        hi = np.where(z, hi, mid)
    return out, float(np.abs(entropy(out) - goal).mean())


def others(q, e, mask):
    n = np.bincount(e[mask], minlength=e.max() + 1)
    s = np.zeros((len(n), q.shape[1]))
    np.add.at(s, e[mask], q[mask])
    return (s.sum(0)[None, :] - s[e]) / (n.sum() - n[e, None])


def run():
    e, v, ms, _ = trials()
    p = load("eye_policies")
    names = [
        "published",
        "integrated",
        "act_integrated",
        "act_integrated_info",
        "current",
        "temporal",
        "uniform",
    ]
    pol = {k: p[k].astype(float) for k in names}
    for k in pol:
        pol[k] = pol[k] / pol[k].sum(1, keepdims=True)
    info = pol["act_integrated_info"]
    motor = pol["act_integrated"]
    pol["info_flat"], f = sharpen(info, motor)
    pol["motor_sharp"], g = sharpen(motor, info)
    log("cross entropy mismatch", f, g)
    assert max(f, g) < 1e-4
    summary = {}
    plain = {}
    for k, z in pol.items():
        a = ms["visual"]
        summary[k] = dict(
            mean_effective=np.exp(entropy(z[a])).mean(),
            modal_share=float(np.max(z[a].mean(0))),
            modal_index=int(z[a].mean(0).argmax()),
            marginal=z[a].mean(0),
            scene_tv=se(e, np.abs(z - others(z, e, a)).sum(1) / 2, a),
            mean_tv_to_full=se(e, np.abs(z - pol["integrated"]).sum(1) / 2, a),
        )
    comparisons = [
        ("act_integrated", "act_integrated_info"),
        ("motor_sharp", "act_integrated_info"),
        ("act_integrated", "info_flat"),
        ("info_flat", "act_integrated_info"),
    ]
    rows = {}
    pack = {}
    for key in [
        "visual",
        "joint",
        "terminal",
        "changed_reward",
        "motor",
        "judge",
        "payoff",
        "payoff_all",
        "zombies",
        "skeletons",
        "hud",
        "blur_motor",
        "blur_on_death",
        "blur_reward",
    ]:
        mask = ms[key]
        val = {k: (q * v[key]).sum(1) for k, q in pol.items()}
        rows[key] = {lhs + "_vs_" + r: se(e, val[lhs], mask, val[r]) for lhs, r in comparisons}
        plain[key] = {}
        for k in [
            "published",
            "current",
            "integrated",
            "act_integrated",
            "act_integrated_info",
            "motor_sharp",
            "uniform",
        ]:
            compare = (others(pol[k], e, mask) * v[key]).sum(1)
            plain[key][k] = se(e, val[k], mask, compare)
            pack[k + "_" + key] = val[k]
            pack["marginal_" + k + "_" + key] = compare
        pack["use_" + key] = mask
    save("direct", e=e, **pack)
    write("direct", dict(summary=summary, matched=rows, conditional=plain))
    for tag in ["terminal", "changed_reward", "payoff", "zombies"]:
        log(tag, rows[tag]["motor_sharp_vs_act_integrated_info"], plain[tag]["act_integrated"])


if __name__ == "__main__":
    run()
