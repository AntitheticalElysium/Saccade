"""Masked interventions on returning world locations. The geographical selector is evaluation-only."""

from .common import CPU, Data, M, OUT, Q, eye, make, np, prior, save, time, torch
from .dream import prefix, branch, advance
from .approach import options


class Masked(M.PlaceStream):
    def read(self, pos, ts, uid, fix):
        super().read(pos, ts, uid, fix)
        blank = M.PlaceStream(self.mem, len(pos), CPU)
        blank.read(pos, ts, uid, fix)
        diff = torch.stack(self.values, 0) - torch.stack(blank.values, 0)
        energy = diff.view(len(self.values), len(pos), M.SLOTS, -1).square().sum((0, 3))
        self.strength.append((energy * self.mask).sum(1))
        self.values = [
            torch.where(
                self.mask[:, :, None], y.reshape(len(pos), M.SLOTS, -1), x.reshape(len(pos), M.SLOTS, -1)
            ).flatten(1)[:, None]
            for x, y in zip(self.values, blank.values)
        ]
        self.look(fix)


def pairs(c, tgt):
    x = c["position"].numpy()
    key = x[:, -1, None] + Q.OFF[[30, 32, 22, 40]]
    n = len(tgt)
    on = np.zeros((4, n, M.SLOTS), bool)
    off = on.copy()
    for j in range(4):
        curr = x[:, 64 + j, None] + Q.OFF
        for i in range(n):
            locations = key[i, tgt[i]]
            # Region under test vs similarly central control locations seen in the older prefix.
            is_goal = (curr[i, None] == locations[:, None]).all(-1).any(0)
            vis = (abs(curr[i, :, None] - x[i, None, :64]) <= [3, 4]).all(-1)
            ages = np.where(vis, np.arange(64), -1).max(1)
            control = (~is_goal) & (np.arange(63) != 31)
            for a in np.flatnonzero(is_goal):
                assert a != 31
                dist = np.abs(Q.OFF).sum(1)
                loss = (
                    100 * (ages < 0)
                    + 10 * ((ages >= 56) != (ages[a] >= 56))
                    + abs(dist - dist[a])
                    + abs(ages - ages[a]) / 64
                )
                k = int(np.argmin(np.where(control, loss, 1e5)))
                on[j, i, a] = off[j, i, k] = True
                control[k] = False
    assert np.array_equal(on.sum(2), off.sum(2)) and not (on & off).any()
    assert (on[-1].sum(1) == tgt.sum(1)).all()
    return torch.from_numpy(on), torch.from_numpy(off)


@torch.no_grad()
def main():
    start = time.monotonic()
    data = Data()
    m, cfg, ctl = make()
    E = eye(m, ctl, "published")
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    h = prior()
    panel = dict(np.load(OUT / "engine.npz"))
    for left in range(0, 160, 8):
        name = "remove%03d" % left
        if (OUT / (name + ".npz")).exists():
            continue
        original = dict(np.load(OUT / f"approach{left:03d}.npz"))
        cases = panel["choices"][original["ix"]]
        rows = [(int(r[0]), int(r[1]) - 67) for r in cases]
        c = data.gather(rows, 68)
        base = prefix(m, c, 64, 351200 + left * 100)
        actual = m.perception(c["frames"][:, 63:], c["fixation"][:, 63:])
        on, off = pairs(c, cases[:, 4:8].astype(bool))
        buf = dict(ix=original["ix"], on=on, off=off)
        for tag, mask in [("unchanged", torch.zeros_like(on)), ("destination", on), ("control", off)]:
            st = branch(base)
            st.bank.__class__ = Masked
            st.bank.strength = []
            for j in range(4):
                st.bank.mask = mask[j]
                if j == 3:
                    capture = []

                    def token(mod, inp):
                        capture.append((inp[0][:, :1].clone(), inp[1]))

                    hook = m.belief.register_forward_pre_hook(token)
                advance(
                    m,
                    E,
                    h,
                    st,
                    c,
                    64 + j,
                    580000 + left * 100 + j * 10,
                    "sensed",
                    actual.p[:, j],
                    actual.v[:, j],
                )
                if j == 3:
                    hook.remove()
            expected = options(m, *capture[0]).numpy()
            movement = torch.stack(
                [
                    h(st.p, st.v, torch.full((8,), a, dtype=torch.long)).exp()[
                        :, h.index(torch.zeros(1, 2))[0]
                    ]
                    for a in (1, 2, 3, 4)
                ],
                1,
            ).numpy()
            if tag == "unchanged":
                np.testing.assert_array_equal(expected, original["sensed_expected"])
                np.testing.assert_array_equal(movement, original["sensed_movement"])
            buf[tag + "_expected"] = expected
            buf[tag + "_movement"] = movement
            buf[tag + "_energy"] = torch.stack(st.bank.strength, 1).numpy()
            buf[tag + "_err"] = (st.p - actual.p[:, -1]).square().mean(-1).numpy()
        save(name, **{k: v.transpose(0, 1).numpy() if torch.is_tensor(v) else v for k, v in buf.items()})
        print(left + 8, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
