"""Fill the last blocks using the identical task seeds, while the forward worker processes early ones."""

from .teacher import history, materialize, score
from .base import OUT, C, np, save, output


def main():
    eps, groups, which, s = history()
    for k in [10, 9]:
        m, _, ctl = C.make(k)
        eye = C.eye(m, ctl)
        for j in range(624, -1, -16):
            name = f"labels{k}_{j:03d}"
            if (OUT / (name + ".npz")).exists():
                continue
            if (OUT / (f"labels{k}_{max(0, j - 80):03d}.npz")).exists():
                return
            ix = which[k][j : j + 16]
            c = materialize(eps, groups[k][j : j + 16])
            np.testing.assert_array_equal(s[ix, 3], c["reward"][:, 32].numpy())
            np.testing.assert_array_equal(s[ix, 4], c["terminated"][:, 32].numpy())
            batch = score(m, c, eye, 10000 * k + j)
            save(name, ix=ix, **batch)
            if j % 64 == 0:
                output(k, j + 16)


if __name__ == "__main__":
    main()
