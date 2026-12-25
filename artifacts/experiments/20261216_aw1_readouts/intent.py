"""Audit what the expert actually did at the prospective decisions, separating a first move from its continuation."""

from .common import C, archive, np, measure, dump, log
from .dataset import read
from .forks import split
from craftax.craftax_classic.constants import Action


def intentions(dev):
    q = archive("forks_dev" if dev else "forks_train")["rows"]
    L, link = split(dev)
    n = L["ep_T"].astype(int)
    p = np.r_[0, (n + 1).cumsum()[:-1]]
    all_ep = q[:, 0]
    match = q[:, 3:5] + 1 == q[:, 2, None]
    take = match.any(1)
    opened = (q[:, 5:7] * match).any(1)
    info = dict(
        n=len(q),
        opportunities=int(take.sum()),
        usage=measure(all_ep, take),
        open_rate=measure(all_ep, opened, take),
    )
    rows = q[take]
    ep = rows[:, 0]
    source = link[ep]
    t = rows[:, 1]
    a = rows[:, 2]
    op = opened[take]
    assert np.all((a >= 1) & (a <= 4))
    observed = p[source] + t
    k = np.arange(12)
    available = (t[:, None] + k) < n[source, None]
    at = (observed - source)[:, None] + k
    at = np.where(available, at, 0)
    actions = L["t_action"][at]
    good = ~L["t_exogenous"][at].astype(bool) & available
    assert np.array_equal(actions[:, 0], a) and good[:, 0].all()
    direction = np.array(list(C.G.MOVE.values()))[a - 1]
    horizon = np.array([5, 5, 4, 4])[a - 1]
    delta = direction * horizon[:, None]
    now = L["s_pos"][observed].astype(int)
    after = observed[:, None] + 1 + k
    pos = L["s_pos"][np.where(available, after, 0)].astype(int) - now[:, None]
    front = delta - direction
    line = actions == a[:, None]
    uninterrupted = good.cumprod(1).astype(bool)
    first = uninterrupted[np.arange(len(a)), horizon - 1]
    same = (line | (k >= horizon[:, None])).all(1)
    approach = (line | (k >= horizon[:, None] - 1)).all(1)
    reached = (pos == delta[:, None]).all(-1) & uninterrupted
    stand = (pos == front[:, None]).all(-1) & uninterrupted
    use = stand[:, :-1] & (actions[:, 1:] == Action.DO.value) & uninterrupted[:, 1:]
    metrics = dict(
        held_to_last_step=same,
        approached=approach,
        kept_second=line[:, 1],
        faced_interaction=(approach & (actions[np.arange(len(a)), horizon - 1] == Action.DO.value)),
        reached=reached[np.arange(len(a)), horizon - 1],
    )
    # The on-path grouping uses future behavior and is strictly retrospective.
    info["uninterrupted"] = measure(ep, first)
    info["open_if_held"] = measure(ep, op, first & same)
    info["open_if_approached"] = measure(ep, op, first & approach)
    info["all_expert_12"] = measure(ep, uninterrupted[:, -1])
    for k, v in metrics.items():
        info[k] = dict(
            all=measure(ep, v, first),
            toward_open=measure(ep, v, first & op),
            toward_blocked=measure(ep, v, first & ~op),
        )
    for key, v in zip(("reached12", "stood12", "interact12"), (reached.any(1), stand.any(1), use.any(1))):
        info[key] = {
            k: measure(ep, v, m & uninterrupted[:, -1])
            for k, m in [("toward_open", op), ("toward_blocked", ~op)]
        }
    log(
        dev,
        [
            (k, round(info[k]["mean"], 4), info[k]["n"])
            for k in ["usage", "open_rate", "uninterrupted", "open_if_held", "open_if_approached"]
        ],
    )
    return info


def border():
    d = read("dev")
    episodes = d["episode"].numpy()[::128]
    with np.load(C.S.LABELS / "s0_dev_labels.npz") as f:
        metas = C.G.episode_grids({k: f[k] for k in f if k.startswith(("s_", "t_", "ep_"))})
    off = C.Q.OFF
    perim = np.array([(r, c) for r in range(-4, 5) for c in range(-5, 6) if abs(r) == 4 or abs(c) == 5])
    targets = np.array(list(C.G.MOVE.values())) * np.array([5, 5, 4, 4])[:, None]
    panel = np.concatenate((perim, targets))
    clear = []
    for e in episodes:
        z = metas[e]
        p = z["pos"][:128]
        grid = z["grid"][:128].reshape(128, 63)
        prev = {}
        rows = []
        for t, pose in enumerate(p):
            rows.append([t - prev[tuple(loc)] if tuple(loc) in prev else -1 for loc in pose + panel])
            for j, loc in enumerate(pose + off):
                if j != 31 and grid[t, j] == 0 and (loc >= 0).all() and (loc < 64).all():
                    prev[tuple(loc)] = t
        clear.append(rows)
    age = np.array(clear)
    expert = d["expert"].numpy().reshape(-1, 128)
    out = {}
    for j, u in [("border", age[:, :, :-4]), ("rays", age[:, :, -4:])]:
        out[j] = dict(
            slots=u.shape[-1],
            mean_known=measure(episodes, (u >= 0).sum(-1), expert),
            any_archived=measure(episodes, (u > 8).any(-1), expert),
            many_archived=measure(episodes, (u > 8).sum(-1) >= 2, expert),
            mean_archived=measure(episodes, (u > 8).sum(-1), expert),
        )
    return out


if __name__ == "__main__":
    dump("intent", dict(train=intentions(False), dev=intentions(True), opportunity=border()))
