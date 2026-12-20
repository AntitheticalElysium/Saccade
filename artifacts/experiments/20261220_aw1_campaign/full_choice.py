"""Integrate over the 49 legal gaze choices holding the AP1 history fixed."""

import evaluate as E
from analysis import gather, judge, np, save, ROOT
from net import torch
from coach import current, start

condition0 = E.condition


def condition(a, snap, next_obs, truth, mask, seed, actual):
    out = condition0(a, snap, next_obs, truth, mask, seed, actual)
    z = start(a, snap)
    if not a.bodies:
        return out
    ix = torch.arange(49, device=a.device)[None].expand(len(mask), -1)
    cmd = snap[3]
    actions = cmd[:, None, None].expand(-1, 4, 1)
    parts = {k: [] for k in a.bodies}
    targets = []
    _, probe, eps = E.random_teacher(len(mask), 4, seed, a.device)
    # Four views per participant, as in the original. End with three repeats to check precision.
    for windows in torch.cat([ix, ix[:, :3]], 1).split(4, 1):
        if a.eye.factor:
            target, _, result = E.teach(a, snap, next_obs, windows.contiguous(), probe, eps, mode=True)
            targets.append(target[:, :, :2])
        else:
            result = current(a, snap, z, windows.contiguous())
        for k, y in result.policy.items():
            parts[k].append(y[:, :, 0].float().log_softmax(2).gather(2, actions)[:, :, 0])
    for k, v in parts.items():
        table = torch.cat(v, 1)
        assert torch.equal(table[:, :3], table[:, 49:]), (table[:, :3] - table[:, 49:]).abs().max()
        out["utility_" + k] = table[:, :49]
        theta = table.gather(1, out["choices"])
        assert torch.equal(theta, out["motor_" + k][:, :4]), (theta - out["motor_" + k][:, :4]).abs().max()
    first = snap[4]
    out["mass"] = z.prob
    if a.eye.factor:
        scored = torch.cat(targets, 1)
        for i, key in enumerate(("joint", "visual")):
            out["return_" + key] = scored[:, :49, i]
            values = scored[:, :, i].gather(1, out["choices"])
            torch.testing.assert_close(values, out[key], atol=2.0e-6, rtol=0.0)
        order = truth[:, 0].argsort()
        perm = torch.empty_like(order)
        perm[order] = order.roll(len(order) // 2)
        y = a.eye(z.features, z.pre.reads, z.pre.c, z.intent[perm])
        out["swap_mass"] = a.eye.dist(y, first, 1)
        out["off_mass"] = a.eye.dist(z.z, first, 1, 0)
        copy = z.z.clone()
        copy[:, :, 2] = 0.0
        out["held_mass"] = a.eye.dist(copy, first, 1)
        out["c2_logit"] = z.z[:, :, 2]
        assert torch.allclose(out["swap_mass"], z.prob) or a.eye.b3
        assert torch.allclose(out["held_mass"], z.prob) or a.eye.c2
    return out


def metrics(z, k):
    id, t, mask = z["site_twin"].T
    pos = {e: i for i, e in enumerate(z["rows"])}
    slot = np.array([pos[e] for e in id])
    u = z["site_utility_" + k].astype(float)
    u -= u.mean(1, keepdims=True)
    p = z["site_mass"].astype(float)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5, rtol=0)
    mu = (p * u).sum(1)
    stats = {
        "expected": mu,
        "best": u.max(1),
        "sigma": np.sqrt((u * u).mean(1)),
        "modal": u[np.arange(len(u)), p.argmax(1)],
    }
    if "site_c2_logit" in z:
        for tag in ("swap", "off", "held"):
            q = z["site_" + tag + "_mass"].astype(float)
            stats["value_" + tag] = ((p - q) * u).sum(1)
            stats["tv_" + tag] = 0.5 * np.abs(p - q).sum(1)
        raw = z["site_c2_logit"].astype(float)
        centered = raw - raw.mean(1, keepdims=True)
        corr = (u * centered).sum(1) / np.maximum(
            1.0e-14, np.linalg.norm(u, axis=1) * np.linalg.norm(centered, axis=1)
        )
        stats["within_correlation"] = corr
        stats["motor_only_max"] = u[np.arange(len(u)), raw.argmax(1)]
        stats["swapped_modal_change"] = p.argmax(1) != z["site_swap_mass"].argmax(1)
    out = {}
    for suffix, sel in [("", (mask & 1) != 0), ("_incl_events", mask > 0)]:
        take = sel & z["site_expert"]
        bins = lambda a: np.bincount(slot[take], weights=np.asarray(a)[take], minlength=len(pos))
        for name, x in stats.items():
            out[name + suffix] = np.stack([bins(x), bins(np.ones(len(u)))], 1)
    if "site_c2_logit" in z:
        for label in ("visual", "joint"):
            quality = z["site_return_" + label].astype(float)
            for variant in ("uniform", "off", "held", "swap"):
                alt = (
                    np.ones_like(p) / 49
                    if variant == "uniform"
                    else z["site_" + variant + "_mass"].astype(float)
                )
                diff = ((p - alt) * (quality - quality.mean(1, keepdims=True))).sum(1)
                for role, bit in [("regular", 1), ("change", 2), ("terminal", 4)]:
                    ix = mask & bit != 0
                    bins = lambda a: np.bincount(slot[ix], weights=np.asarray(a)[ix], minlength=len(pos))
                    out[f"{role}_{label}_{variant}"] = np.stack([bins(diff), bins(np.ones(len(diff)))], 1)
    return out


def report():
    keys = ("00", "10", "01", "11")
    table = {}
    for k in keys:
        z = gather("samples_matched_" + ("ramp_" if k.endswith("1") else "live_") + k)
        table[k] = metrics(z, "revise")
    pairs = [("11", "00"), ("11", "10"), ("11", "01"), ("10", "00"), ("01", "00"), ("11", "10", "01", "00")]
    judge(table, pairs, "full_choices", z["rows"])
    m = gather("samples_matched_motors")
    q = {k: metrics(m, k) for k in ["post", "prior", "revise"]}
    judge(q, [("revise", "prior"), ("revise", "post")], "full_motors", m["rows"])


if __name__ == "__main__":
    report()
