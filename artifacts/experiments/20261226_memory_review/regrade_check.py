"""Compare independently produced fresh-aim advice to the new judge's files, without running either teacher."""

from paired import G, D, dump, np


def main():
    advice = np.load(D / "maze_advice.npz")
    z = np.load(D / "maze_metadata.npz")
    cells = []
    allq = 0
    for i, (g, j) in enumerate(zip(z["g"], z["j"])):
        path = G / "any" / f"labels-{int(g):05d}.npz"
        if not path.is_file():
            continue
        with np.load(path) as q:
            y = q[f"{j}_any"].astype(int)
            assert y.shape == (1000, 18)
        initial = G.parent / "20261224_maze_teacher/labels" / f"label-20261223_maze_judge-{int(g):05d}.npz"
        with np.load(initial) as q:
            labels = np.where(q[f"{j}_taught"], q[f"{j}_teach"], 6)
        np.testing.assert_array_equal(y[:, :6], labels)
        allq += labels.size
        ids = advice["ids"]
        if i not in ids:
            continue
        row = np.where(ids == i)[0][0]
        pupil = advice["y"][row, :, 3:6]
        control = y[np.arange(1000)[:, None], z["goal"][i, :, None] + np.array([0, 6, 12])]
        np.testing.assert_array_equal(control, pupil)
        cells.append(i)
    print("Original teacher vs revised labels", allq, "independent reconstructed decisions", len(cells) * 3000)
    if len(cells) == 48:
        assert allq == 720000
        dump("regrade_check", dict(raw=allq, independent=len(cells) * 3000, mazes=len(cells), different=0))


if __name__ == "__main__":
    main()
