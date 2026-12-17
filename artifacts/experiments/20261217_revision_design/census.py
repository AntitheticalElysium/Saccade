"""Descriptive evidence support only. Labels do not reach an agent."""

import numpy as np
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "20261217_memory_design_review" / "run"
ACTIONS = (5, 7, 8, 9, 10)
OFF = np.array([(i, j) for i in range(-3, 4) for j in range(-4, 5)], dtype=np.int32)
DIR = np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])
BINS = [0, 500, 1000, 2000, 3000, 5000]


def world(pos, packed, face, action, dead, sleep, real_change=None):
    # The rows are observations. A command on row i occurs between rows i and i+1.
    n = len(pos)
    p = pos.astype(np.int32)
    xy = p @ np.array([64, 1], np.int32)
    key = xy[:, None] + (OFF @ np.array([64, 1], np.int32))
    life = np.r_[0, dead[: n - 1].cumsum()]
    at = face.astype(np.int32) @ np.array([64, 1], np.int32)
    valid = (packed % 32) > 1
    valid[:, 31] = False
    clear = valid & (packed < 32)
    a, c = np.nonzero(clear)
    ids = key[a, c]
    ix = np.argsort(ids, kind="stable")
    a, c, ids = a[ix], c[ix], ids[ix]
    b = packed[a, c]
    t = np.arange(len(a))
    same = ids == np.roll(ids, 1)
    same[0] = False
    prev = np.roll(a, 1)
    earlier = np.roll(b, 1)
    gap = a - prev
    prior = same & (gap > 8)
    change = same & (b != earlier)
    # Latest witnessed transition at this location. Never credit the query itself.
    last = np.maximum.accumulate(np.where(change | ~same, t, 0))
    witnessed = prior & ~change & change[last]
    consistent = prior & ~change & ~change[last]
    assert (prior == ((change & prior) | witnessed | consistent)).all()
    start = np.zeros(n, int)
    start[np.unique(xy, return_index=True)[1]] = 1
    poses = np.r_[np.zeros(5, int), start.cumsum()][:n]
    # Load with all pending final writes committed on a life boundary (opportunity upper variant).
    flush = np.maximum.accumulate(np.where(np.r_[False, dead[: n - 1]], np.r_[0, start.cumsum()[:-1]], 0))
    flushed = np.maximum(poses, flush)
    eligible = np.isin(action, ACTIONS) & ~sleep
    i0 = np.maximum(0, a - 1)
    cmd = eligible[i0] & (at[i0] == ids)
    immediate = change & (gap == 1) & (life[prev] == life[a])
    ripening = change & (earlier == 15) & (b == 16)
    destruction = change & np.isin(earlier, [11, 12]) & (b == 7)
    outside = ripening | destruction
    # A different last observation after a blind interval is ambiguous; report it separately.
    direct = immediate & cmd & ~outside
    # For each clear observation, check its next clear view. If the next *step* shows an
    # entity on the same tile, this is a visible temporary obstruction, possibly lasting longer.
    nx = (a + 1).clip(max=n - 1)
    rel = p[a] - p[nx] + OFF[c]
    slot = (rel[:, 0] * 9 + rel[:, 1] + 31).clip(0, 62)
    visible = (abs(rel[:, 0]) <= 3) & (abs(rel[:, 1]) <= 4) & (slot != 31) & (life[nx] == life[a]) & (nx > a)
    blocked = visible & (packed[nx, slot] >= 32)
    obstruction = blocked & np.roll(same & ~change, -1) & (life[np.roll(a, -1)] == life[a])
    aimed = eligible[a] & (at[a] == ids)
    # Same commanded interaction with same target terrain (pooling locations and directions):
    # how many true and null edits and obstructions are in the support?
    next_clear = visible & ~blocked & aimed
    edited = next_clear & (b != packed[nx, slot])
    if real_change is not None:
        assert (edited[next_clear] == real_change[a[next_clear]]).all()
    h = np.zeros((17, 17, 3), int)
    for j, sel in enumerate([edited, next_clear & ~edited, obstruction & aimed]):
        np.add.at(h[:, :, j], (action[a[sel]], b[sel]), 1)
    # Count distinct witnessed changes leading to an archived later prediction.
    used = np.unique(last[witnessed])
    # Count occurrences in archive and occurrences which would also admit direct gradients
    # at 64 or 256 steps under the most favorable chunk alignment.
    out = dict(
        steps=n,
        poses=int(start.sum()),
        cells=len(np.unique(ids)),
        over=int((poses > 256).sum()),
        over_flush=int((flushed > 256).sum()),
        clear=len(a),
        archive=prior.sum(),
        archive_over=(poses[a[prior]] > 256).sum(),
        archive_over_flush=(flushed[a[prior]] > 256).sum(),
        changed_return=(change & prior).sum(),
        stable=consistent.sum(),
        witnessed=witnessed.sum(),
        witness_over=(poses[a[witnessed]] > 256).sum(),
        events=len(used),
        prior_life=(life[a[witnessed]] != life[a[last[witnessed]]]).sum(),
        last_prior_life=(life[a[witnessed]] != life[prev[witnessed]]).sum(),
        recent_update=(a[witnessed] - a[last[witnessed]] < 64).sum(),
        late_update=(a[witnessed] - a[last[witnessed]] >= 256).sum(),
        after_last_256=(gap[witnessed] >= 256).sum(),
        latest_post_same=(xy[a[witnessed]] == xy[a[last[witnessed]]]).sum(),
        cross_view=(xy[a[witnessed]] != xy[a[last[witnessed]]]).sum(),
        obstacles=obstruction.sum(),
        obstacles_aimed=(obstruction & aimed).sum(),
        changes=change.sum(),
        consecutive=(immediate).sum(),
        commanded_immediate=(direct).sum(),
        other_immediate=(immediate & ~cmd & ~outside).sum(),
    )
    for k, mask in dict(
        direct=direct, plant=ripening, destroy=destruction, external=outside, immediate=immediate
    ).items():
        out[k + "_change"] = mask.sum()
        out[k + "_unique"] = mask[used].sum()
        out[k + "_return"] = mask[last[witnessed]].sum()
        out[k + "_immediate_return"] = (mask & immediate)[last[witnessed]].sum()
    out["other_return"] = out["witnessed"] - out["direct_return"] - out["external_return"]
    # Extra descriptive strata decided after looking at the aggregate counts.
    # Restrict external change to consecutive clear observations and a non-manipulation
    # command anywhere (even an unrelated manipulation disqualifies this trial).
    passive = immediate & outside & ~np.isin(action[i0], ACTIONS)
    # For matched changes and nonchanges, require the next clear inspection to be
    # from the next step, then a further return after >8. Never use the return as update.
    q = t[witnessed]
    v = last[q]
    age = a[q] - a[v]
    shots = q - v
    cross = xy[a[q]] != xy[a[v]]
    first = np.unique(v)
    out["passive_change"] = passive.sum()
    out["passive_unique"] = passive[first].sum()
    out["passive_return"] = passive[v].sum()
    out["passive_plant_unique"] = (passive & ripening)[first].sum()
    out["passive_cross"] = (passive[v] & cross).sum()
    out["passive_cross_unique"] = len(np.unique(v[passive[v] & cross]))
    out["passive_cross_life"] = (passive[v] & (life[a[q]] != life[a[v]])).sum()
    out["passive_cross_life_unique"] = len(np.unique(v[passive[v] & (life[a[q]] != life[a[v]])]))
    out["passive_cross_one"] = (passive[v] & cross & (shots == 1)).sum()
    out["one_sighting"] = (shots == 1).sum()
    out["three_sightings"] = (shots <= 3).sum()
    out["cross_one"] = (cross & (shots == 1)).sum()
    out["change_of_life_one"] = ((shots == 1) & (life[a[q]] != life[a[v]])).sum()
    # Does the returning camera already have *clear* evidence from its own viewpoint?
    # Sorted by place then time. Slot is equivalent to camera position for a fixed place in Classic.
    keyslot = ids * 64 + c
    sort = np.argsort(keyslot, kind="stable")
    pred = np.empty_like(sort)
    pred[sort] = np.roll(sort, 1)
    same_slot = (keyslot[pred[q]] == keyslot[q]) & (pred[q] < q)
    stale_pose = same_slot & (pred[q] < v) & (b[pred[q]] != b[q])
    new_pose = ~same_slot
    for k, sel in [
        ("stale_pose", stale_pose),
        ("new_pose", new_pose),
        ("no_post", ~same_slot | (pred[q] < v)),
    ]:
        out[k] = sel.sum()
        out[k + "_events"] = len(np.unique(v[sel]))
        out[k + "_passive"] = len(np.unique(v[sel & passive[v]]))
        out[k + "_life"] = len(np.unique(v[sel & (life[a[v]] != life[a[q]])]))
    # Earliest long-gap return following each distinct witnessed transition.
    first_return = q[np.r_[True, v[1:] != v[:-1]]] if len(q) else q
    assert np.array_equal(last[first_return], first)
    age_first = a[first_return] - a[first]
    out["first_late"] = (age_first >= 256).sum()
    out["first_prior_life"] = (life[a[first_return]] != life[a[first]]).sum()
    out["first_life_unrefreshed"] = (life[a[first_return]] != life[prev[first_return]]).sum()
    out["first_same_life_repeat"] = (life[a[first_return]] == life[prev[first_return]]).sum()
    out["unchanged_at_obstruction"] = (obstruction & (packed[nx, slot] % 32 == b)).sum()
    for length in (64, 256):
        out[f"first_phase_{length}"] = np.maximum(length - age_first, 0).sum()
        out[f"first_phase_last_{length}"] = np.maximum(length - gap[first_return], 0).sum()
    # A random chunk phase, with only one row per action, never credits t through
    # the earlier writer if a gradient stops at the boundary.
    for length in (64, 256):
        out[f"phase_{length}"] = np.maximum(length - age, 0).sum()
        out[f"last_phase_{length}"] = np.maximum(length - gap[q], 0).sum()
    # An attempted command at an already clear location, then a clear confirmation
    # one step later, then a gap >8 with the same answer. Match failures to successes
    # on the exact world, location, prior terrain, and action. Count disjoint pairs.
    starts = t[next_clear]
    starts = starts[starts + 2 < len(a)]
    starts = starts[prior[starts + 2] & ~change[starts + 2] & same[starts + 1]]
    assert (a[starts + 1] == a[starts] + 1).all()
    # Exclude autonomous events from this control and count passive trials separately.
    starts = starts[~outside[starts + 1]]
    idx = (ids[starts] * 17 + b[starts]) * 17 + action[a[starts]]
    ok = edited[starts]
    out["immediate_success_return"] = ok.sum()
    out["immediate_no_edit_return"] = (~ok).sum()
    _, group = np.unique(idx, return_inverse=True)
    group = group.ravel()
    out["paired_attempts"] = np.minimum(
        np.bincount(group[ok], minlength=len(idx)), np.bincount(group[~ok], minlength=len(idx))
    ).sum()
    # How much support is available if the confirmation may be followed by
    # additional clear views before a return? Require no witnessed change in between.
    idx_next = np.minimum.accumulate(np.where(prior & ~change, t, len(t))[::-1])[::-1]
    src = t[next_clear]
    src = src[src + 1 < len(t)]
    src = src[~outside[src + 1]]
    dst = idx_next[src + 1]
    same_run = (dst < len(t)) & (last[dst.clip(max=len(t) - 1)] == last[src + 1])
    src = src[same_run]
    label = (ids[src] * 17 + b[src]) * 17 + action[a[src]]
    _, group = np.unique(label, return_inverse=True)
    ok = edited[src]
    out["paired_later"] = np.minimum(
        np.bincount(group[ok], minlength=len(src)), np.bincount(group[~ok], minlength=len(src))
    ).sum()
    out["later_success"] = ok.sum()
    out["later_no_change"] = (~ok).sum()
    # Obstructed after a clear view, next clear evidence after >8 unchanged.
    blocked_gap = obstruction & np.roll(prior, -1)
    out["blocked_long"] = blocked_gap.sum()
    out["blocked_long_passive"] = (blocked_gap & ~np.isin(action[a], ACTIONS)).sum()
    out["blocked_long_passive_cross"] = (
        blocked_gap & ~np.isin(action[a], ACTIONS) & (xy[a] != np.roll(xy[a], -1))
    ).sum()
    out["blocked_long_aimed"] = (blocked_gap & aimed).sum()
    # Descriptive overlap test. Could the learner separate a newly witnessed external change
    # from a moving occluder by looking at just the previously seen kind of ground?
    # Mass-matched records: same commanded action, same prior terrain, no manipulation commands.
    no_cmd = ~np.isin(action[a], ACTIONS)
    exposed = first[passive[first]] - 1
    assert np.all(no_cmd[exposed])
    stays = visible & ~blocked & no_cmd & (packed[nx, slot] == b)

    def before_return(source):
        i = t[source]
        i = i[i + 1 < len(t)]
        dest = idx_next[i + 1]
        return i[(dest < len(t)) & (last[dest.clip(max=len(t) - 1)] == last[i])]

    blind = before_return(obstruction & no_cmd)
    nothing = before_return(stays)
    hits = np.zeros((17, 17, 4), int)
    for idx, t0 in enumerate((exposed, blind, nothing, t[obstruction & no_cmd])):
        np.add.at(hits[:, :, idx], (action[a[t0]], b[t0]), 1)
    # Exact within-world availability. Row duplication across changes and null observations
    # makes these ceilings on the number of potential comparisons.
    for label, other in [("obstructed", blind), ("same", nothing)]:
        for unit, code in [("world", b.astype(int)), ("site", ids * 17 + b)]:
            sig = code * 17 + action[a]
            left, count1 = np.unique(sig[exposed], return_counts=True)
            right, count2 = np.unique(sig[other], return_counts=True)
            _, ia, ib = np.intersect1d(left, right, return_indices=True)
            out[label + "_" + unit + "_matched"] = np.minimum(count1[ia], count2[ib]).sum()
    out["passive_return_blocks"] = len(blind)
    out["passive_return_compatible"] = len(nothing)
    # Can normal placement give us a true update and a moving obstruction under
    # the same command, target and previous terrain? Aiming uses the recorded body direction.
    updated = first[direct[first]] - 1
    assert np.all(aimed[updated])
    covered = before_return(obstruction & aimed)
    # Immediate next observation after the partial obstruction remains unknown to the agent.
    # For all later returns, compatible clear confirmations can intervene.
    prompt = obstruction & aimed & np.roll(prior, -1)
    single = t[prompt]
    any_blocked = t[obstruction & aimed]
    hits2 = np.zeros((17, 17, 4), int)
    early = updated[prior[updated + 2] & ~change[updated + 2]]
    for j, rows in enumerate((updated, covered, early, single)):
        np.add.at(hits2[:, :, j], (action[a[rows]], b[rows]), 1)
    for name, positive, negative in [
        ("later", updated, covered),
        ("single", early, single),
        ("all", t[edited & ~np.roll(outside, -1)], any_blocked),
    ]:
        for unit, code in [("world", b.astype(int)), ("site", ids * 17 + b)]:
            sig = code * 17 + action[a]
            left, c1 = np.unique(sig[positive], return_counts=True)
            right, c2 = np.unique(sig[negative], return_counts=True)
            _, ia, ib = np.intersect1d(left, right, return_indices=True)
            out["active_" + name + "_" + unit] = np.minimum(c1[ia], c2[ib]).sum()
    out["active_changed"] = len(updated)
    out["active_blocked"] = len(covered)
    out["active_single_changed"] = len(early)
    out["active_single_blocked"] = len(single)
    # Earliest return after an update is the least affected by repeated retrieval opportunities.
    out["first_stale_pose"] = stale_pose[np.r_[True, v[1:] != v[:-1]]].sum() if len(q) else 0
    # Distinct poses above threshold at these first returns.
    out["first_over"] = (poses[a[first_return]] > 256).sum()
    out["over_512"] = (poses[a[prior]] > 512).sum()
    out["over_1024"] = (poses[a[prior]] > 1024).sum()
    return np.array(list(out.values()), dtype=np.int64), list(out), h, poses, hits, hits2


def dev():
    z = dict(np.load("artifacts/eda/s0/s0_dev_labels.npz"))
    e, t = 0, 0
    for length, ep in zip(z["ep_T"], z["ep_eps"]):
        r = slice(e, e + length + 1)
        p = z["s_pos"][r].astype(int)
        g = z["s_view"][r].reshape(-1, 63).copy()
        for k in ("zombies", "skeletons", "cows", "arrows"):
            delta = z["s_" + k + "_p"][r].astype(int) - p[:, None]
            i, j = np.where(z["s_" + k + "_m"][r] & (np.abs(delta) <= [3, 4]).all(-1))
            g[i, 31 + delta[i, j] @ [9, 1]] |= 32
        yield (
            round(float(ep), 2),
            (
                p,
                g,
                p + DIR[z["s_dir"][r]],
                np.r_[z["t_action"][t : t + length], 0],
                np.zeros(len(p), bool),
                z["s_sleep"][r],
            ),
        )
        e += length + 1
        t += length


def persistent(mode, i):
    name = f"{mode}_{i}_{int(mode == 'yield')}_1.npz"
    u = dict(np.load(ROOT / "run" / name))
    d = dict(np.load(OLD / name))
    for j in range(128):
        yield (
            d["pos"][:, j],
            u["packed"][j],
            d["face"][:, j],
            d["a"][:, j],
            d["dead"][:, j],
            u["sleep"][j],
            u["changed"][j],
        )


def collate(items):
    data = []
    counts = []
    curves = []
    passive = []
    active = []
    for args in items:
        x, names, h, v, pairs, aimed = world(*args)
        active.append(aimed)
        passive.append(pairs)
        data.append(x)
        counts.append(h)
        curves.append(v)
    return dict(
        counts=np.stack(data),
        names=np.array(names),
        actions=np.stack(counts),
        passive=np.stack(passive),
        active=np.stack(active),
        load=np.stack(curves) if len(curves[0]) == 5000 else np.array([]),
    )


def main():
    tic = time.monotonic()
    eps, data = zip(*dev())
    parts = dict(dev=collate(data))
    parts["dev"]["eps"] = np.array(eps)
    for m in ["origin", "yield"]:
        for i in range(4):
            k = m + str(i)
            parts[k] = collate(persistent(m, i))
            print(k, round(time.monotonic() - tic, 1), flush=True)
    np.savez_compressed(
        ROOT / "counts.npz", **{k + "_" + str(n): v for k, q in parts.items() for n, v in q.items()}
    )
    print("complete", json.loads((ROOT / "transition_shares.json").read_text())["0.1"]["time_share"])


if __name__ == "__main__":
    main()
