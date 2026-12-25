"""Engine truth only for retrospective grading. Never consulted by any reader."""

from reset import *


def run():
    results = {}
    for name, folder, groups in panels:
        c = Counter()
        for g in groups:
            with np.load(folder / f"meta{g}.npz") as rec:
                pos, first, packed, valid = [rec[k] for k in ["pos", "first", "packed", "valid"]]
            j, k = np.where(first & (np.arange(first.shape[1])[None, :] > 0))
            delta = pos[j, 0].astype(int) - pos[j, k].astype(int)
            indices = 31 + delta[:, 0] * 9 + delta[:, 1]
            assert np.abs(delta).max() <= 3
            site = packed[j, k, indices] % 32
            moved = (delta != 0).any(1)
            c.update(int(v) for v in site[moved])
        print(name, c)
        results[name] = dict(c)
    (root / "occupancy.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    run()
