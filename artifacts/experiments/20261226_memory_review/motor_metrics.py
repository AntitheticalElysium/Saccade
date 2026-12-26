"""Grade current pilot choices twice, against the original exam and fresh-aim teacher. No label can change a choice."""

from paired import np, load, D, estimate, dump, ci_diff


def metrics(raw, labels, groups, names, require=None, verbose=True):
    r = raw
    n = len(names)
    assert r.shape[1] == 4 + 2 * n
    choices = r[:, 4 + n :].astype(int)
    assert len(np.unique(r[:, 0])) % 2 == 0
    ids = np.searchsorted(np.unique(r[:, 0]), r[:, 0]) // 2
    ok = labels < choices.max() + 1
    # The set of plausible labels is the known action space, not the largest chosen class.
    if require is not None:
        ok = require
    result = {}
    for label, m in groups.items():
        use = ok & m
        world = ids[use]
        if use.sum() < 5:
            continue
        correct = (choices[use] == labels[use, None]).astype(float)
        switches = choices[use] != choices[use, 0:1]
        delta = correct[:, 0:1] - correct
        e = estimate([*correct.T, *delta.T, *switches.T], world)
        piece = result[label] = {
            "n": int(use.sum()),
            "pairs": len(np.unique(world)),
            "same_label": float(np.mean(labels[use] == r[use, 3])),
        }
        if piece["same_label"] == 1.0:
            logs = r[use, 4 : 4 + n]
            score = estimate([*-logs.T, *(logs[:, 0:1] - logs).T], world)
        else:
            score = None
        for j, name in enumerate(names):
            f = piece[name] = dict(
                acc=e[j],
                drop=e[n + j],
                flips=e[2 * n + j],
                lost=int((delta[:, j] > 0).sum()),
                gained=int((delta[:, j] < 0).sum()),
            )
            if score is not None:
                f.update(nll=score[j], nll_cost=score[n + j])
        if verbose:
            fmt = lambda c: "%+.2f [%+.2f,%+.2f]" % tuple(100 * np.asarray(piece[names[c]]["drop"]))
            print(
                label,
                piece["n"],
                "%.2f" % (100 * piece["own"]["acc"][0]),
                "other",
                fmt(1),
                "none",
                fmt(2),
                "recent",
                fmt(3),
                ("given " + fmt(4)) if names[4] == "handed over" else "",
            )
    return result


def exam(world, k):
    z = load(world, k, "motor")
    if z is None:
        return
    r = z["rows"].astype(float)
    names = z["names"].tolist()
    q, t, need, best = r[:, :4].T.astype(int)
    choices = r[:, 4 + len(names) :].astype(int)
    assert (best[need < 2] < 17).all()
    out = {}
    ids = np.searchsorted(np.unique(q), q) // 2
    if world == "craftax":
        meta = dict(np.load(D / "craftax_metadata.npz"))
        # The recorder indexes transitions. The worker inserted one reset observation per intervening life.
        f = np.full((144, int(meta["clock"].max()) + 3), -1)
        for w in range(144):
            f[w, meta["clock"][w]] = np.arange(2520)
        b = f[q, t]
        tested = (b >= 0) & (meta["short"][q, b] < 255)
        short = meta["short"][q, b].astype(int)
        full = meta["full"][q, b].astype(int)
        assert np.array_equal(np.where(tested, full, 17), best)
        np.testing.assert_array_equal(need, np.where(tested, (full == short).astype(int), 2))
        awake = ~meta["sleep"][q, b]
        prev = meta["prev"][q, b]
        history = meta["exogenous"][q, np.maximum(0, b - 1)]
        old = (need == 0) & awake
        simple = (need == 1) & awake
        sure = meta["kl"][q, b] > 0.5
        move = lambda a: (a >= 1) & (a <= 4)
        turn = move(best) & move(prev) & (best != prev)
        gap = move(best) & move(short) & (short != best)
        panels = {
            "all old": need == 0,
            "all recent": need == 1,
            "old awake": old,
            "recent awake": simple,
            "sleep old": (~awake) & (need == 0),
            "awake": awake,
            "old despite divergence": old & sure,
            "old low divergence": old & ~sure,
            "old previous repeated": old & (prev == best),
            "old change": old & (prev != best),
            "old turn": old & turn,
            "old full and short walk": old & gap,
            "old short repeats wrong action": old & (short == prev),
            "old neither repeats": old & (prev != best) & (prev != short),
            "old previous random": old & history,
            "old previous expert": old & ~history,
            "recent change": simple & (prev != best),
            "recent turn": simple & turn,
            "old nonrandom": old & ~meta["exogenous"][q, b],
            "old do": old & (best == 5),
            "old build": old & (best >= 7),
            "old movement": old & move(best),
        }
        out["labels"] = metrics(r, best, panels, names, tested)
        habits = {}
        for title, group in panels.items():
            m = group & tested & (prev >= 0)
            if m.sum() < 5:
                continue
            h = choices[m]
            dat = np.column_stack(
                [
                    prev[m] == best[m],
                    prev[m] == short[m],
                    prev[m] == meta["action"][q[m], b[m]],
                    h == prev[m, None],
                    h == short[m, None],
                    h == best[m, None],
                ]
            )
            x = estimate(dat.astype(float).T, ids[m])
            habits[title] = {
                "prev_is_best": x[0],
                "prev_is_short": x[1],
                "prev_is_recorded": x[2],
                "KL_full_short": float(np.mean(meta["kl"][q[m], b[m]])),
            }
            for j, nm in enumerate(names):
                habits[title][nm] = {
                    a: x[3 + c * len(names) + j] for c, a in enumerate(("repeat", "follow_short", "follow_full"))
                }
        out["habits"] = habits
        sel = old & turn
        print(
            "old awake turns",
            sel.sum(),
            "fraction copying",
            habits["old turn"]["own"]["repeat"],
            "short",
            habits["old turn"]["own"]["follow_short"],
        )
    else:
        meta = dict(np.load(D / "maze_metadata.npz"))
        ans = dict(np.load(D / "maze_advice.npz"))
        g = np.searchsorted(ans["ids"], q)
        np.testing.assert_array_equal(ans["ids"][g], q)
        a, b, c, e, f, h, j = ans["y"][g, t].T
        seen = meta["known"][q, t]
        shown = meta["area"][q, t] >= 25
        want = (~shown) & ((a != b) | (a != c))
        truth = (~shown) & ((e != f) | (e != h))
        recorded = np.where(a >= 6, 2, np.where(want, 0, 1))
        corrected = np.where(e >= 6, 2, np.where(truth, 0, 1))
        if np.array_equal(best, a):
            np.testing.assert_array_equal(need, recorded)
            out["native_judge"] = "earlier aim"
        else:
            np.testing.assert_array_equal(best, e)
            np.testing.assert_array_equal(need, corrected)
            out["native_judge"] = "fresh aim"
        # Checkpoint 2's exam used the earlier teacher. Reconstruct both groups at either age.
        need = recorded
        focus = (e < 6) & seen & ~shown
        strict = seen & (meta["age"][q, t] >= 65)
        never = meta["y_ever"][q, t] == 0
        print("benchmark", k)
        out["registered"] = metrics(
            r,
            a,
            {
                "old": need == 0,
                "recent": need == 1,
                "old known": (need == 0) & seen,
                "old search": (need == 0) & ~seen,
                "old wall": focus & (a != c),
                "old thing": focus & (a != b),
                "search": ~seen,
            },
            names,
            a < 6,
        )
        print("fresh", k)
        use = {
            "all": e < 6,
            "old": truth,
            "recent": ~truth,
            "old known": truth & seen,
            "old search": truth & ~seen,
            "search": ~seen,
            "shown": shown,
            "hidden": focus,
            "hidden65": strict,
            "true65 changed": strict & truth,
            "old thing": (e != f) & focus,
            "old wall": (e != h) & focus,
            "only item": (e != f) & (e == h) & focus,
            "only layout": (e == f) & (e != h) & focus,
            "both": (e != f) & (e != h) & focus,
            "expired both": (e != j) & focus,
            "old unpaid": strict & never,
            "old paid": strict & ~never,
            "just_switched": meta["switch"][q, t],
            "old wall unpaid": (e != h) & focus & never,
            "old wall recent thing": (e != h) & focus & (meta["since25"][q, t] <= 64),
            "old wall needs change": (e != h) & focus & (e != meta["prev"][q, t]),
            "original goal": focus & (meta["goal"][q, t] == meta["orig"][q, t]),
            "other goal": focus & (meta["goal"][q, t] != meta["orig"][q, t]),
            "agreement": e == a,
            "fresh divergence": e != a,
        }
        out["corrected"] = metrics(r, e, use, names, e < 6)
        out["correction"] = dict(
            legacy=int(((need == 0) & (a < 6)).sum()),
            revised=int((truth & (e < 6)).sum()),
            overlap=int(((need == 0) & truth & (e < 6)).sum()),
            old_labels_disagree=int(((a < 6) & (e < 6) & (a != e)).sum()),
            invalid=int((e >= 6).sum()),
        )
        for z0, m in [
            ("all", e < 6),
            ("old", truth & (e < 6)),
            ("object", strict & (e < 6)),
            ("search", ~seen & (e < 6)),
        ]:
            out["correction"][z0] = dict(
                repeat_teacher=ci_diff((e[m] == meta["prev"][q[m], t[m]]).astype(float), ids[m]),
                repeat_motor=ci_diff((choices[m, 0] == meta["prev"][q[m], t[m]]).astype(float), ids[m]),
            )
    dump(f"motor_{world}_{k}", out)


if __name__ == "__main__":
    for scene in ["craftax", "maze"]:
        for k in [2, 1]:
            exam(scene, k)
