"""AP1-only measurements. Camera geometry and simulator truth stay on this side of the readout."""

import numpy as np
import torch
from . import gates as G

OFF = np.column_stack((np.arange(63) // 9 - 3, np.arange(63) % 9 - 4))
INTERIOR = np.flatnonzero((np.abs(OFF) < [3, 4]).all(1) & (np.abs(OFF).sum(1) > 1))
DELTA = np.array([[0, 0], [-1, 0], [0, -1], [0, 1], [1, 0]])


def shift_scores(prev, current):
    ref = current[..., INTERIOR, :].float()
    out = []
    for r, c in DELTA:
        err = prev[..., INTERIOR + r * 9 + c, :].float() - ref
        out.append((err - err.mean(-2, keepdim=True)).square().mean((-1, -2)))
    return torch.stack(out, -1).cpu().numpy()


def movements(prev, current, expected):
    scores = shift_scores(prev, current)
    pick = DELTA[scores.argmin(-1)]
    best = np.sort(scores, axis=-1)
    strong = (best[..., 1] > 0) & (best[..., 0] <= 0.8 * best[..., 1])
    return (pick == expected).all(-1), strong, pick


def exposure(ep, times, *, include_history=False):
    """Last CLEAR sighting. A covered cell cannot refresh the age or reveal a change."""
    positions = ep["pos"]
    view = ep["view"].reshape(len(positions), 63)
    clear = (ep["grid"].reshape(len(positions), 63) == 0) & (np.arange(63) != 31)
    loc = positions[:, None, :] + OFF
    clear &= ((loc >= 0) & (loc < 64)).all(-1)
    i, c = np.nonzero(clear)
    place = loc[i, c] @ [64, 1]
    ix = np.lexsort((i, place))
    i, c, place = i[ix], c[ix], place[ix]
    prev = np.r_[False, place[1:] == place[:-1]] if len(place) else np.empty(0, bool)
    gap = np.full_like(view, -1, dtype=int)
    changed = np.zeros_like(view, bool)
    gap[i[prev], c[prev]] = i[prev] - np.roll(i, 1)[prev]
    value = view[i, c]
    changed[i[prev], c[prev]] = value[prev] != np.roll(value, 1)[prev]
    _, start, code = np.unique(positions, axis=0, return_index=True, return_inverse=True)
    exact = (times - start[code.reshape(-1)[times]]) >= 5
    result = view[times], clear[times], gap[times], changed[times], exact
    if not include_history:
        return result
    # Prefix count resets at every new world location. A changed observation is eligible as
    # old evidence only at a later clear visit. The present target cannot qualify itself.
    earlier = np.zeros_like(clear)
    if len(i):
        events = changed[i, c].astype(int)
        number = events.cumsum() - events
        first = np.maximum.accumulate(np.where(~prev, np.arange(len(i)), 0))
        earlier[i, c] = number > number[first]
    return (*result, earlier[times])


def panels(L, ep, ts):
    pieces = []
    order = []
    for e, item in enumerate(G.episode_grids(L)):
        rows = np.flatnonzero(ep == e)
        if len(rows):
            pieces.append(exposure(item, ts[rows], include_history=True))
            order.extend(rows)
    restore = np.argsort(order)
    target, clear, gap, changed, exact, earlier = [np.concatenate(parts)[restore] for parts in zip(*pieces)]
    old = clear & (gap > 8)
    return target, dict(
        clear=clear,
        unseen=clear & (gap == -1),
        recent=clear & (gap >= 1) & (gap <= 8),
        archive=old,
        stable_archive=old & ~changed,
        archive_changed=old & changed,
        archive_after_seen_change=old & earlier & ~changed,
        stable_recent_after_seen_change=clear & (gap >= 1) & (gap <= 8) & earlier & ~changed,
        exact_archive=old & exact[:, None],
        shifted_archive=old & ~exact[:, None],
        gap_9_16=old & (gap <= 16),
        gap_17_64=old & (gap > 16) & (gap <= 64),
        gap_65_256=old & (gap > 64) & (gap <= 256),
        gap_257_plus=old & (gap > 256),
        changed=clear & changed,
    )


def measure(a, mask, ep, b=None):
    """Episode-clustered, paired ratio over individual events, including games with no exposure in resampling."""
    a, mask = np.broadcast_arrays(np.asarray(a, float), np.asarray(mask, bool))
    if not mask.any():
        return None
    _, idx = np.unique(ep, return_inverse=True)

    def total(z):
        return np.bincount(idx, weights=np.broadcast_to(z, mask.shape).reshape(len(ep), -1).sum(1))

    count = total(mask)
    val = total(a * mask)
    other = total(np.asarray(b, float) * mask) if b is not None else np.zeros_like(val)
    n = count.sum()
    result = dict(n=int(n), episodes=int((count > 0).sum()), mean=float(val.sum() / n))
    if b is not None:
        result.update(reference=float(other.sum() / n), difference=float((val - other).sum() / n))
    if result["episodes"] < 2:
        result["ci95"] = None
        return result
    rng = np.random.default_rng(15121)
    # Compress duplicates before drawing episodes. The denominator is resampled along with the numerator.
    sums = []
    for _ in range(10):
        sample = rng.integers(0, len(count), (200, len(count)))
        den = count[sample].sum(1)
        num = (val - other)[sample].sum(1)
        sums.append(num[den > 0] / den[den > 0])
    result["ci95"] = np.quantile(np.concatenate(sums), [0.025, 0.975]).tolist()
    return result


@torch.no_grad()
def terrain(reader, p, v, device):
    def batch(a, b):
        x = torch.cat([a[:, :63].half(), b[:, None].half().expand(-1, 63, -1)], -1)
        return reader(x.flatten(0, 1).to(device))["terr"].argmax(-1).view(-1, 63).cpu().numpy()

    return np.concatenate([batch(a, b) for a, b in zip(p.split(1024), v.split(1024))])


def movement_report(ep, action, truth, initial, frames):
    expected = truth
    active = np.isin(action, list(G.MOVE))
    moved = expected.any(-1)
    result = {}
    for key, value in frames.items():
        hit, strong, pick = movements(initial, value, expected)
        result[key] = dict(
            exact=measure(hit, active, ep),
            open=measure(hit, active & moved, ep),
            blocked=measure(hit, active & ~moved, ep),
            confident=measure(strong, active, ep),
            confident_exact=measure(hit, strong & active, ep),
            stationary=measure(hit, ~active & ~moved, ep),
            direction_when_blocked=measure(pick.any(-1), active & ~moved, ep),
        )
    return result


def alternative_report(reader, forks, dev):
    rows, facts, roots = forks
    if not rows:
        return dict(status="unmeasured", games=0)
    ep = np.array([q["index"] for q in rows])
    prev, p, v, mean = [torch.stack([r[k] for r in rows]) for k in ("previous", "p", "v", "mean")]
    truth = facts["pos"][ep, :, 0] - facts["initial"][ep, None]
    hit, _, _ = movements(prev[:, None], p, truth)
    awake = movements(prev[:, None], torch.stack([r["sensed"] for r in rows]), truth)[0][:, 1:5]
    moved = truth[:, 1:5].any(-1)
    valid = moved.any(1) & (~moved).any(1)
    opened = moved.argmax(1)
    blocked = (~moved).argmax(1)
    other = (moved & (np.arange(4) != opened[:, None])).argmax(1)
    row = np.arange(len(ep))
    ok = hit[:, 1:5]
    paired = ok[row, opened] & ok[row, blocked]
    two = ok[row, opened] & ok[row, other]
    # The terrain scorer compares the actual first-step alternative labels, never a proposed displacement.
    tiles = terrain(reader, p.flatten(0, 1), v.flatten(0, 1), dev).reshape(len(ep), 6, 63)
    goal = facts["terrain"][ep, :, 0, :]
    eligible = np.array([roots[i]["cohort"] == "interaction" for i in ep])
    diff = (goal[:, 0] != goal[:, 5]) & eligible[:, None]
    good = (tiles[:, 0] == goal[:, 0]) & (tiles[:, 5] == goal[:, 5])
    reward = facts["reward"][ep, :, 0]
    informed = np.ptp(reward, axis=1) > 1e-6
    regret = reward.max(1) - reward[row, mean.numpy().argmax(1)]
    return dict(
        status="measured",
        games=len(ep),
        current_address="previous position held",
        sensed_minus_held=dict(
            open=measure(awake, moved, ep, ok),
            both_open_blocked=measure(awake[row, opened] & awake[row, blocked], valid, ep, paired),
            two_open=measure(awake[row, opened] & awake[row, other], moved.sum(1) > 1, ep, two),
        ),
        both_open_blocked=measure(paired, valid, ep),
        two_open=measure(two, moved.sum(1) > 1, ep),
        open=measure(ok, moved, ep),
        blocked=measure(ok, ~moved, ep),
        all_four=measure(ok.all(1), np.ones(len(ep), bool), ep),
        stationary=measure(hit[:, [0, 5]], np.ones((len(ep), 2), bool), ep),
        interaction_and_wait=measure(good, diff, ep),
        reward_regret=measure(regret, informed, ep),
        best_immediate_reward=measure(regret < 1e-6, informed, ep),
        random_regret=measure(reward.max(1) - reward.mean(1), informed, ep),
    )


def readings(reader, enc, L, ep, ts, gen, side, forks, dev):
    n = len(side["prior"]["p"])
    ids = ep[:n]

    def grab(k, lag=0):
        return torch.stack([enc[e][k][t - lag] for e, t in zip(ep, ts)])

    truth = (grab("pos") - grab("pos", 1)).numpy()
    prev = grab("p", 1)
    p = grab("p")
    v = grab("v")
    action = grab("prev_action").numpy()
    movement = movement_report(ep, action, truth, prev, dict(real=p, sensed=gen["p"]))
    control = movement_report(
        ids,
        action[:n],
        truth[:n],
        prev[:n],
        dict(real=p[:n], sensed=gen["p"][:n], **{k: s["p"] for k, s in side.items()}),
    )
    target, masks = panels(L, ids, ts[:n])
    true_read = terrain(reader, p[:n], v[:n], dev) == target

    def error(z):
        return (z["p"][:n, :63].float() - p[:n, :63].float()).square().mean(-1).cpu().numpy()

    def correct(z):
        return terrain(reader, z["p"][:n], z["v"][:n], dev) == target

    loss, ok = error(gen), correct(gen)
    variants = {arm: (error(value), correct(value)) for arm, value in side.items()}
    table = {}
    for name, k in masks.items():
        row = dict(ground_from_real=measure(true_read, k, ids), ground_from_generated=measure(ok, k, ids))
        for arm, (mse, recall) in variants.items():
            row[arm] = dict(
                sensed_minus_control_mse=measure(loss, k, ids, mse),
                sensed_minus_control_ground=measure(ok, k, ids, recall),
            )
        table[name] = row

    def slot_error(z):
        return (z["p"][:n].float() - p[:n].float()).square().mean(-1).numpy()

    slot = slot_error(gen)
    shifted = truth[:n].any(1)
    by_slot = {}
    for area, sl in [("hud", slice(63, 81)), ("map", slice(0, 63))]:
        for cond, sel in [("moved", shifted), ("stationary", ~shifted)]:
            by_slot[area + "_" + cond] = {
                name: measure(slot[:, sl], sel[:, None], ids, slot_error(ctrl)[:, sl])
                for name, ctrl in side.items()
            }
    return dict(
        current_read_mse_differences=by_slot,
        sampled_transitions=len(ep),
        distinct_transitions=len(set(zip(ep, ts))),
        paired_transitions=n,
        movement=movement,
        paired_movement=control,
        place=table,
        engine_forks=alternative_report(reader, forks, dev),
    )


def changed_returns(L):
    """Evaluation-only census. One row per differing return, with the actual last CLEAR class."""
    rows = []
    for e, game in enumerate(G.episode_grids(L)):
        t = np.arange(len(game["pos"]))
        view, _, gap, changed, _ = exposure(game, t)
        time, cell = np.nonzero(changed & (gap > 8))
        earlier = time - gap[time, cell]
        local = game["pos"][time] + OFF[cell] - game["pos"][earlier]
        src = 31 + local @ [9, 1]
        for j, u, c, old in zip(time, earlier, cell, src):
            if view[j, c] == view[u, old]:
                raise RuntimeError("Invalid changed-return join")
            rows.append((e, j, c, u, old, view[u, old], view[j, c]))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 7)


def changed_report(reader, enc, rows, generated, prior, dev):
    if not len(rows):
        return {"status": "unmeasured", "cells": 0}
    e, t, cell, earlier, src, old, current = rows.T

    def actual(times):
        return {k: torch.stack([enc[j][k][u] for j, u in zip(e, times)]) for k in ("p", "v")}

    index = np.arange(len(e))

    def decode(x, c):
        return terrain(reader, x["p"], x["v"], dev)[index, c]

    previous = decode(actual(earlier), src)
    real = decode(actual(t), cell)
    full = decode(generated, cell)
    empty = decode(prior, cell)
    readable = (previous == old) & (real == current)
    any_cell = np.ones_like(readable)
    return dict(
        status="descriptive_only",
        cells=len(rows),
        episodes=len(set(e)),
        real_previous=measure(previous == old, any_cell, e),
        real_current=measure(real == current, any_cell, e),
        both_readable=measure(readable, any_cell, e),
        old_ground_intact_vs_prior=measure(full == old, any_cell, e, empty == old),
        new_ground_intact_vs_prior=measure(full == current, any_cell, e, empty == current),
        old_ground_readable=measure(full == old, readable, e, empty == old),
        new_ground_readable=measure(full == current, readable, e, empty == current),
    )
