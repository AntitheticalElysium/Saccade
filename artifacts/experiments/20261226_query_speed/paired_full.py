"""The same opposing goals as the earlier review, now at every available patch."""

from records import D, B, np, save, estimate
from budget_read import decide
from maze_cpu import net, prep, note, EX, torch
from consistent import episode
from cue_design import Z
import json, gc


@torch.no_grad()
def run():
    model, cfg, w = net(2)
    plans = json.loads((B / "legal.json").read_text())
    other = np.load(B / "legal.npz")
    result = []
    for who, assignment in plans.items():
        if not assignment["count"]:
            continue
        i = int(who)
        pairs = []
        for path in sorted((B / "run").glob(f"legal2_{i}_*.npz")):
            a = int(path.stem.rsplit("_", 1)[-1])
            part = dict(np.load(path))
            if not part["strict"].any():
                continue
            z = dict(np.load(path.with_name(path.name.replace("legal2", "probe2"))))
            pairs.append((a, part, z))
        assert sum(z["strict"].sum() for _, z, _ in pairs) == assignment["count"]
        for second in [False, True]:
            dest = D / "run" / f"full_{i}_{int(second)}.npz"
            if dest.exists():
                continue
            if not second:
                life, st, _ = prep(i, model, cfg)
            else:
                life, st = episode(i, model, cfg, other[f"{i}_sequence"], other[f"{i}_rewards"])
            stop = assignment["end"]
            np.testing.assert_array_equal(life["c"]["reward"][0, :stop], np.r_[0, Z["reward"][i]][:stop])
            scores = []
            for a, part, z in pairs:
                win = EX.Window(model, cfg, life, st, 0, a)
                w.motor.entries = 5120
                today = decide(w, st, win, a, "exam", (8192, 0, 8192))
                target = part["alt"] if second else z["own"]
                np.testing.assert_array_equal(today.argmax(-1).numpy(), target.argmax(-1))
                np.testing.assert_allclose(today.numpy(), target, rtol=1.0e-4, atol=0.002)
                training = decide(w, st, win, a, "usual", (5120, 0, 5120))
                full = decide(w, st, win, a, "complete", None)
                w.motor.entries = 8192
                full_exam = decide(w, st, win, a, "complete", None)
                scores.append(torch.stack([today, training, full, full_exam], 1).numpy()[part["strict"]])
                del win
                note(i, a, "alternate", second, "kept", part["strict"].sum())
            np.savez_compressed(dest, y=np.concatenate(scores))
            del st, life
            gc.collect()
        names = ("i", "t", "goalcmd", "altcmd")
        f = np.concatenate([np.stack([z[k][part["strict"]] for k in names], 1) for a, part, z in pairs])
        result.append((f, *[np.load(D / "run" / f"full_{i}_{j}.npz")["y"] for j in range(2)]))
    f, a, b = map(np.concatenate, zip(*result))
    i, t, one, two = f.T.astype(int)
    assert len(i) == 386 and len(np.unique(i)) == 10
    u, v = a.argmax(-1), b.argmax(-1)
    both = (u == one[:, None]) & (v == two[:, None])
    assert both[:, 0].sum() == 17 and (u[:, 0] != v[:, 0]).sum() == 62
    rows = np.arange(len(i))

    def gap(x):
        return x[rows, :, one] - x[rows, :, two]

    score = 0.5 * ((u == one[:, None]) * 1.0 - (v == one[:, None]) + (v == two[:, None]) - (u == two[:, None]))
    z = {}
    for j, name in enumerate(["exam", "train", "all_train", "all_exam"]):
        comp = [
            s[:, j]
            for s in (both, u != v, score, 0.5 * (gap(a) - gap(b)), both * 1.0 - both[:, :1], u != u[:, :1], v != v[:, :1])
        ]
        z[name] = dict(
            both=int(both[:, j].sum()),
            switch=int((u[:, j] != v[:, j]).sum()),
            **dict(
                zip(
                    ["both_rate", "switch_rate", "net", "odds", "delta_both", "original_change", "alt_change"],
                    estimate(np.stack(comp), i),
                )
            ),
        )
        print(name, z[name]["both"], z[name]["switch"], z[name]["delta_both"])
    save("paired_full", z)


if __name__ == "__main__":
    run()
