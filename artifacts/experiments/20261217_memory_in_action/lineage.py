"""Characterize the old anchor via the native route. Labels enter only after inference."""

from .core import np, torch, Q, S, restore, OLD, log, measure, save, write


@torch.no_grad()
def main():
    m, _, _ = OLD.make("cpu")
    mem = m.denoiser.place
    z = restore("drawing")
    e, t = z["rows"][:, :2].T
    lab = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    rows = []
    for ep, g in enumerate(Q.G.episode_grids(lab)):
        for i in np.flatnonzero(e == ep):
            when = t[i]
            p = g["pos"][: when + 1].astype(int)
            pos = torch.tensor(p - p[:1])
            seen = torch.cat(
                [torch.ones(when, 1, dtype=torch.long), torch.arange(when)[:, None], pos[:-1]], 1
            )
            u = torch.ones((1, 1), dtype=torch.long)
            support, al = mem.route(seen[None], u, u * int(when), pos[None, -1:], u.bool())
            src = np.full(63, -1)
            xy = np.zeros((63, 2), int)
            if support.item():
                src[:] = np.arange(63)
                xy[:] = p[-1]
            if al is not None:
                pose = al.g_phase.numpy() @ np.linalg.pinv(mem.location.W.double().numpy()).T
                np.testing.assert_allclose(pose, pose.round(), rtol=0, atol=0.001)
                src[al.dst.numpy()] = al.src.numpy()
                xy[al.dst.numpy()] = pose.round().astype(int)[al.group.numpy()] + p[0]
            V = g["view"].reshape(len(g["pos"]), -1)
            grid = g["grid"].reshape(len(g["pos"]), -1)
            for slot in np.flatnonzero(z["eligible"][i]):
                k = src[slot]
                target = z["y"][i, slot]
                assert target == V[when, slot] or not z["clear"][i, slot]
                world = p[-1] + Q.OFF[slot]
                shifted = world - p[:-1]
                ok = (abs(shifted) <= np.abs(Q.OFF).max(0)).all(1) & (shifted != 0).any(1)
                latest = np.where(ok)[0][-1]
                slot_last = np.where((Q.OFF == shifted[latest]).all(1))[0].item()
                assert when - latest > 8
                prior = (
                    np.flatnonzero((p[: when - mem.window] == xy[slot]).all(-1))
                    if k >= 0
                    else np.empty(0, int)
                )
                valid = bool(len(prior))
                aligned = valid and np.array_equal(xy[slot] + Q.OFF[k], world)
                same = valid and k == slot_last and latest == prior[-1]
                target_seen = V[prior, k] if valid else np.empty(0)
                rows.append(
                    [
                        i,
                        slot,
                        k,
                        slot_last,
                        valid,
                        aligned,
                        same,
                        when - prior[-1] if valid else -1,
                        when - latest,
                        int((target_seen == target).sum()),
                        len(prior),
                        int(V[latest, slot_last] == target),
                        int(grid[latest, slot_last] == 0),
                        int(V[prior[-1], k] == target) if valid else -1,
                    ]
                )
    x = np.array(rows, dtype=int)
    save("donor_lineage", records=x)
    i, c, k, last, ok, aligned, same, age, delay, correct, n, good, clear, known = x.T
    edit = z["changed"][i, c]
    assert edit.sum() == (z["changed"] & z["eligible"]).sum()
    a = z["native_draw"][i, :, c]
    b = z["latest_draw"][i, :, c]
    target = z["y"][i, c, None]
    result = {}
    for key, mask in [
        ("all", edit),
        ("same", edit & (same == 1)),
        ("different", edit & (same == 0)),
        ("never_updated", edit & (correct == 0)),
        ("last_outdated", edit & (known == 0)),
        ("last_correct", edit & (known == 1)),
        ("minority", edit & (correct > 0) & (correct * 2 < n)),
        ("clear_stable", z["stable"][i, c]),
        ("total", i >= 0),
    ]:
        result[key] = dict(
            n=int(mask.sum()),
            mismatch=int(((aligned == 0) & mask).sum()),
            null=int(((ok == 0) & mask).sum()),
            slot_match=int(((same == 1) & mask).sum()),
            last_correct=int(((known == 1) & mask).sum()),
            new_correct=int(((good == 1) & mask).sum()),
            last_clear=int(((clear == 1) & mask).sum()),
            memory_age=np.median(age[mask]).item() if mask.any() else None,
            compared_age=np.median(delay[mask]).item() if mask.any() else None,
            accuracy=measure(e[i], (b == target).mean(1), mask, (a == target).mean(1)),
        )
        log(key, result[key])
    write("lineage", result)


if __name__ == "__main__":
    main()
