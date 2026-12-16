"""Pair decisions at game level. Average per-draw scores, not predictions, across independently fitted heads."""

from .common import C, OUT, torch, log, np, measure, save, dump, archive
from .fit import MOTION, MOTOR, SEEDS, rebuild, location, vocabulary
from .dataset import read
import sys


def cls(x, code):
    hit = (x[..., None, :] == code).all(-1)
    assert hit.any(-1).all()
    return hit.argmax(-1)


def probs(x):
    return torch.as_tensor(x).double().softmax(-1).numpy()


def kld(p, y):
    return -np.log(np.take_along_axis(p, y[None, ..., None], axis=-1)[..., 0].clip(1e-25))


def collect(k, n):
    paths = sorted(OUT.glob(k + "[0-9][0-9][0-9].npz"))
    assert len(paths) == n, (k, len(paths))
    return C.combine([dict(np.load(p)) for p in paths])


def rawcode():
    code = vocabulary(read("train")).numpy()
    assert code.shape == (5, 2)
    return code


def states():
    z = collect("state", 32)
    ii = z["ix"].argsort()
    np.testing.assert_array_equal(z["ix"][ii], np.arange(256))
    return {k: torch.tensor(x[ii]) for k, x in z.items() if k != "ix"}


@torch.no_grad()
def branch_predictions(kind, models, seeds, dev, code):
    needed = states()
    N = len(needed["b"])
    results = {}
    step = 1 if kind == "motor" else 17
    cond = {k: v.repeat_interleave(step, dim=0) for k, v in needed.items() if k != "post"}
    if kind == "motion":
        cond["post"] = needed["post"].flatten(0, 1)
    commands = torch.arange(step).repeat(N)

    def calc(net, field=None):
        entries = []
        for i in torch.arange(N * step).split(256):
            pred = net(net.inputs(cond, i, field), None if kind == "motor" else commands[i])
            entries.append(pred[:, 0] if kind == "motor" else pred)
        return torch.cat(entries).reshape((N, step, -1) if kind == "motion" else (N, -1)).numpy()

    for name in models:
        nets = [rebuild(kind, name, seed) for seed in seeds]
        results[name] = probs(np.stack([calc(net) for net in nets]))
        if name in ("world", "joint", "fusion"):
            for alt in ("empty", "foreign"):
                results[name + "_" + alt] = probs(np.stack([calc(net, alt) for net in nets]))
    if kind == "motion":
        h = C.prior()
        order = cls(code, h.protos.numpy())
        results["historical"] = (
            h(cond["p"], cond["v"], commands).exp().numpy().reshape(1, N, 17, -1)[..., order]
        )
    save("fork_" + kind, **results)
    return results


def marks(ep, t):
    with np.load(C.S.LABELS / "s0_dev_labels.npz") as z:
        starts = np.r_[0, (z["ep_T"].astype(int) + 1).cumsum()[:-1]]
        p = starts[ep] + t
        out = dict(
            night=z["s_light"][p] < 0.5,
            asleep=z["s_sleep"][p].astype(bool),
            random=z["t_exogenous"][p - ep].astype(bool),
            event=z["t_reward"][p - ep] != 0,
        )
        pos = z["s_pos"][p].astype(int)
        for k in C.G.KINDS[:3]:
            out[k] = (
                z["s_" + k + "_m"][p].astype(bool)
                & (np.abs(z["s_" + k + "_p"][p].astype(int) - pos[..., None, :]) <= [3, 4]).all(-1)
            ).any(-1)
        return out


def motion_scores(p, y, mask, code):
    hit = p.argmax(-1) == y[None]
    correct = np.take_along_axis(p, y[None, ..., None], -1)[..., 0]
    stopped = code[y].__eq__(0).all(-1)
    stay = p[..., np.where((code == 0).all(1))[0][0]]
    return dict(
        nll=kld(p, y).mean(0),
        mode=hit.mean(0),
        sample=correct.mean(0),
        brier=((stay - stopped) ** 2).mean(0),
        all_ok=hit.all(-1).mean(0),
        per_seed=[a[mask].mean() for a in correct],
    )


def motor_scores(p, actions):
    return dict(nll=kld(p, actions).mean(0), mode=(p.argmax(-1) == actions).mean(0), per_seed=kld(p, actions))


def natural(kind, small=False):
    motion = kind == "motion"
    models, seeds = (MOTION, SEEDS[:2]) if motion else (MOTOR, SEEDS)
    if small:
        models = [m for m in models if (OUT / f"{kind}_{m}_{seeds[-1]}.npz").exists()]
    if kind == "motor" and not small and (OUT / "motor_direct_16203.npz").exists():
        models = [*models, "direct"]
    val = {}
    d = read("dev")
    code = rawcode()
    e = d["episode"].numpy().reshape(-1, 128)[:, 0]
    a = d["target"].numpy().reshape(-1, 128)
    dy = d["movement"].numpy().reshape(-1, 128, 2)
    tags = marks(e[:, None], np.arange(128)[None, :])
    mask = d["expert"].numpy().reshape(-1, 128)
    np.testing.assert_array_equal(mask, ~tags["random"])
    exposure = d["supported"].float().mean(1).view(-1, 128).numpy()
    with np.load(C.S.LABELS / "s0_dev_labels.npz") as f:
        L = {k: f[k] for k in f.files if k.startswith(("s_", "t_", "ep_"))}
    meta = C.G.episode_grids(L)
    gaps = np.stack([C.Q.exposure(meta[i], np.arange(128))[2] for i in e])
    old = (gaps > 8).any(2)
    cohorts = dict(
        all=np.ones_like(a, bool),
        night=tags["night"],
        day=~tags["night"],
        sleep=tags["asleep"],
        awake=~tags["asleep"],
        expert=mask,
        random=~mask,
        events=tags["event"],
        zombie=tags["zombies"],
        returning=old,
        other=~old,
        high_support=exposure > 0.8,
    )
    groups = {}
    candidates = {}
    for m in models:
        data = [archive(f"{kind}_{m}_{seed}") for seed in seeds]
        for key in ["pred", "empty", "foreign"] if m in ("world", "joint", "fusion", "direct") else ["pred"]:
            p = probs(np.stack([z[key] for z in data]))
            tag = m if key == "pred" else m + "_" + key
            candidates[tag] = p
        ck = [torch.load(location(kind, m, s), map_location="cpu", weights_only=True) for s in seeds]
        val[m] = dict(
            npars=ck[0]["npars"],
            steps=[z["best"] for z in ck],
            seconds=[z["time"] for z in ck],
            val_losses=[min(u[2] for u in z["epochs"]) for z in ck],
        )
    if motion:
        h = C.prior()
        candidates["historical"] = (
            h(d["p"], d["v"], d["target"]).exp().numpy()[None, ..., cls(code, h.protos.numpy())]
        )
        direction = (a > 0) & (a <= 4)
        cohorts.update(
            directional=direction,
            open=direction & dy.any(2),
            blocked=direction & ~dy.any(2),
            awake_block=direction & ~dy.any(2) & ~tags["asleep"],
            dark_dir=direction & tags["night"],
            other_dir=direction & ~tags["night"],
        )
        for m, p in candidates.items():
            q = p.reshape(len(p), -1, 128, 5)
            scores = motion_scores(q, cls(dy, code), direction, code)
            # Position error over contiguous real observations. Same quantile per model.
            u = np.random.default_rng(1503).random((16, len(e), 128))
            pos = []
            for v in q:
                step = code[(u[..., None] > v.cumsum(-1)[None]).sum(-1).clip(max=len(code) - 1)]
                drift = np.concatenate([np.zeros_like(step[:, :, :1]), (step - dy).cumsum(2)], 2)
                pos.append(((drift[:, :, 16:] - drift[:, :, :-16]) == 0).all(-1).mean(0))
            scores["pose"] = np.mean(pos, 0)
            groups[m] = scores
        baseline = "perception"
    else:
        for m, p in candidates.items():
            q = p[:, :, 0].reshape(len(p), -1, 128, 17)
            stats = motor_scores(q, a)
            stats["per_seed"] = [x[mask].mean() for x in stats["per_seed"]]
            stats["mtp"] = kld(p, d["actions"].numpy()).mean(0).reshape(len(e), 128, 8)
            if m != "world":
                base = candidates["world"] if "world" in candidates else p
                stats["vs_world_tv"] = 0.5 * abs(base[:, :, 0] - p[:, :, 0]).sum(-1).mean(0).reshape(
                    len(e), 128
                )
            groups[m] = stats
        cohorts = {k: v & mask for k, v in cohorts.items() if k not in ("random", "expert")}
        baseline = "raw"
    answer = {}
    for name, metrics in groups.items():
        row = dict(seeds=metrics["per_seed"])
        for k in ["nll", "mode", "sample", "brier"] if motion else ["nll", "mode"]:
            row[k] = {sub: measure(e, metrics[k], sel, groups[baseline][k]) for sub, sel in cohorts.items()}
            if "world" in groups:
                row[k + "_vs_world"] = {
                    sub: measure(e, metrics[k], sel, groups["world"][k])
                    for sub, sel in cohorts.items()
                    if sub in ("all", "returning", "directional", "other", "zombie")
                }
        if motion:
            row["pose"] = measure(e, metrics["pose"], y=groups[baseline]["pose"])
        else:
            row["mtp"] = measure(
                e, metrics["mtp"], d["mask"].numpy().reshape(len(e), 128, 8), groups[baseline]["mtp"]
            )
            if "vs_world_tv" in metrics:
                row["vs_world_tv"] = measure(e, metrics["vs_world_tv"], mask)
        answer[name] = row
        log(
            name,
            "nll",
            round(row["nll"]["all"]["mean"], 5),
            "mode",
            round(row["mode"]["all"]["mean"], 4),
            "move, pose" if motion else "return",
            np.round(
                [row["sample"]["directional"]["mean"], row["pose"]["mean"]]
                if motion
                else [row["nll"]["returning"]["mean"]],
                4,
            ),
        )
    if not small:
        dump("natural_" + kind, dict(val=val, results=answer))
        save(
            "natural_" + kind,
            e=e,
            target=a,
            movement=dy,
            mask=mask,
            old=old,
            **{k: v.astype("f") for k, v in candidates.items()},
        )


def forks(kind):
    motion = kind == "motion"
    models, seeds = (MOTION, SEEDS[:2]) if motion else (MOTOR, SEEDS)
    code = rawcode()
    g = C.OUT / "engine.npz"
    panel = dict(np.load(g))
    z = branch_predictions(kind, models, seeds, None, code)
    cases = panel["choices"]
    ep, t, a = cases[:, :3].astype(int).T
    ex = ~marks(ep, t)["random"]
    target = panel["delta"]
    informed = np.ptp(panel["reward"][:, 1:].mean(1), 1) > 1e-6
    answer = {}
    delta = target[:, 1:5]
    open_ = delta.any(2)
    mixed = open_.any(1) & ~open_.all(1)
    groups = {}
    if motion:
        use = np.arange(1, 5)[None] != a[:, None]
        masks = dict(
            all=np.ones_like(use),
            different=use,
            recorded=~use,
            open=open_,
            blocked=~open_,
            returning=cases[:, 4:8].astype(bool),
        )
        for name, p in z.items():
            prob = p[:, :, 1:5]
            scores = motion_scores(prob, cls(delta, code), use, code)
            chosen = prob[..., np.flatnonzero((code == 0).all(1))[0]].argmin(2)
            scores["choose_open"] = open_[np.arange(len(ep))[None], chosen].mean(0)
            groups[name] = scores
        reference = groups["perception"]
    else:
        masks = dict(expert=ex, all=np.ones_like(ex), informative=informed, expert_informative=informed & ex)
        truth = panel["reward"][:, 1:].mean(1)
        for name, p in z.items():
            s = motor_scores(p, a)
            s["per_seed"] = s["per_seed"][:, ex].mean(1)
            s["expected"] = (truth[None] * p).sum(-1).mean(0)
            s["regret"] = truth.max(1) - s["expected"]
            s["chosen"] = truth[np.arange(len(ep))[None], p.argmax(2)].mean(0)
            s["motion"] = (open_.astype(float)[None] * p[:, :, 1:5]).sum(2).mean(0)
            groups[name] = s
        reference = groups["world"]
    for name, metrics in groups.items():
        row = dict(seeds=metrics["per_seed"])
        for k, x in metrics.items():
            if k == "per_seed":
                continue
            if k in ("all_ok", "choose_open", "motion"):
                row[k] = measure(ep, x, None if k == "all_ok" else mixed, reference[k])
                continue
            row[k] = {label: measure(ep, x, sel, reference[k]) for label, sel in masks.items()}
        answer[name] = row
        log(
            name,
            "branch",
            np.round(
                [row["sample"]["all"]["mean"], row["choose_open"]["mean"]]
                if motion
                else [row["nll"]["expert"]["mean"], row["expected"]["informative"]["mean"]],
                4,
            ),
        )
    dump("branch_" + kind, answer)


if __name__ == "__main__":
    if "--fork" in sys.argv:
        forks(sys.argv[1])
    else:
        natural(sys.argv[1], "--partial" in sys.argv)
