"""Which present instructions can differ at one physical history? Recorded large probe mazes."""

from pathlib import Path
import numpy as np, torch, json

D = Path(__file__).resolve().parent
R = D.parent / "20261226_memory_review"
c = Path.home() / ".cache/saccade_runs"
Z = dict(np.load(R / "maze_metadata.npz"))
facts = torch.load(c / "20261224_maze_motor/facts.pt", map_location="cpu", mmap=True, weights_only=False)


def info(i):
    g, j = int(Z["g"][i]), int(Z["j"][i])
    f = facts[f"maze-v2:{g}:{j}"]
    return {k: x.numpy() for k, x in f.items()}


def arrays(i):
    f = info(i)
    assert len(f["colours"]) == 6
    t = np.arange(1000)
    x = Z["goal"][i].astype(int)
    reward = Z["reward"][i]
    touch = f["touched"]
    assert np.array_equal((touch >> x) & 1, reward)
    prev = np.r_[0, touch[:-1]]
    picks = (prev[:, None] >> np.arange(6)) & 1 == 0
    last = np.maximum.accumulate(np.where(f["shown"], t[:, None], -1), axis=0)
    reset = np.r_[True, reward[:-1] > 0]
    newer = np.maximum.accumulate(np.where(reset, t, 0))
    not_touched_since = np.maximum.accumulate(np.where(picks, -1, t[:, None]), axis=0) < newer[:, None]
    # Every alternative could have been assigned at the latest legal boundary with no different reward through t.
    eligible = not_touched_since & (f["teach"] < 6) & (f["noticed"] > 0)
    eligible &= (f["teach"][t, x][:, None] < 6) & (f["noticed"][t, x][:, None] > 0)
    different = eligible & (f["teach"] != f["teach"][t, x, None])
    gap = t[:, None] - last
    hidden = last >= 0
    far = hidden & (gap >= 65)
    shown = f["shown"].astype(bool)
    return dict(
        t=t,
        goal=x,
        new=reset,
        touch=touch,
        boundary=newer,
        valid=picks,
        eligible=eligible,
        different=different,
        far=far,
        shown=shown,
        both_far=far[t, x, None] & far,
        both_shown=shown[t, x, None] & shown,
        one_shown=shown[t, x, None] ^ shown,
        known=f["noticed"] > 0,
        command=f["teach"],
    )


def main():
    counts = {}
    allstates = {}
    for i in range(len(Z["g"])):
        q = arrays(i)
        t = q["t"]
        own = q["goal"]
        ix = q["different"]
        for g, cond in dict(all=t >= 0, redraw=q["new"] & (t > 0), not_start=t >= 8, redraw_after8=q["new"] & (t >= 8)).items():
            tally = counts.setdefault(g, {})
            for k, sel in dict(
                total=cond,
                known=cond & q["known"][t, own],
                both_known=cond & (q["eligible"].sum(1) > 1),
                different=cond & ix.any(1),
                hidden=cond & (ix & q["both_far"]).any(1),
                visible=cond & (ix & q["both_shown"]).any(1),
                one_shown=cond & (ix & q["one_shown"]).any(1),
            ).items():
                tally.setdefault(k, []).append(int(sel.sum()))
        a = allstates.setdefault(i, {})
        for k in ("different", "both_far", "both_shown", "one_shown", "boundary", "command", "goal", "new", "eligible"):
            a[k] = q[k]
    summary = {g: {k: (int(np.sum(v)), int(np.count_nonzero(v))) for k, v in z.items()} for g, z in counts.items()}
    print(summary)
    (D / "opportunities.json").write_text(json.dumps(summary, indent=1) + "\n")
    np.savez_compressed(D / "run" / "pairs.npz", **{k: np.stack([a[k] for a in allstates.values()]) for k in allstates[0]})


if __name__ == "__main__":
    main()
