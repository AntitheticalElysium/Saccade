"""A previously seen place has just returned. Can the next choice exploit that fact?"""

from .common import CPU, Data, M, OUT, Q, S, W, eye, make, np, prior, save, time, torch
from .dream import prefix, branch, advance


def options(model, pt, carry):
    n = len(pt)
    b = model.belief
    _, s = b(pt, carry)
    cmd = torch.arange(17)[None].expand(n, -1)
    outs = []
    for j in range(17):
        y, _ = b(b.action(cmd[:, j : j + 1]), s)
        out = model.outcome
        h = out.features(y[:, 0], None)
        outs.append((out.bin_logp(h).exp() * out.bin_value).sum(1))
    return torch.stack(outs, 1)


@torch.no_grad()
def run():
    data = Data()
    m, cfg, ctl = make()
    E = eye(m, ctl, "published")
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    h = prior()
    reader = S.load_reader(W / "s1/results.reader.pt", W / "ckpt_10.pt", "cpu")
    panel = dict(np.load(OUT / "engine.npz"))
    n = 8
    W0 = 64
    H = 4
    start = time.monotonic()
    # All the informative cases plus a fixed random subset of uninformative cases, 160 total.
    values = panel["reward"][:, 1:].mean(1)
    changes = np.ptp(values, axis=1) > 1e-6
    selected = np.sort(
        np.r_[
            np.flatnonzero(changes),
            np.random.default_rng(601230).choice(np.flatnonzero(~changes), 160 - int(changes.sum()), False),
        ]
    )
    for left in range(0, len(selected), n):
        name = f"approach{left:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        take = selected[left : left + n]
        cases = panel["choices"][take]
        rows = [(int(r[0]), int(r[1]) - W0 - H + 1) for r in cases]
        c = data.gather(rows, W0 + H)
        base = prefix(m, c, W0, 351200 + left * 100)
        actual = m.perception(c["frames"][:, W0 - 1 :], c["fixation"][:, W0 - 1 :])
        buf = dict(ix=take)
        # Same world, four paired conditions. Suppression affects dreamed writes and reads only.
        for arm, empty in [("sensed", False), ("sensed", True), ("sample", False), ("sample", True)]:
            st = branch(base)
            pre = arm + ("_empty_" if empty else "_")
            alive = torch.ones(n, dtype=torch.bool)
            for j in range(H):
                if empty:
                    st.bank = M.PlaceStream(m.denoiser.place, n, CPU)
                if j == H - 1:
                    capture = []

                    def token(mod, inp):
                        capture.append((inp[0][:, :1].clone(), inp[1]))

                    hook = m.belief.register_forward_pre_hook(token)
                result = advance(
                    m, E, h, st, c, W0 + j, 580000 + left * 100 + j * 10, arm, actual.p[:, j], actual.v[:, j]
                )
                if j == H - 1:
                    hook.remove()
                alive &= ~result["death"]
            assert len(capture) == 1
            expected = options(m, *capture[0])
            assert expected.shape == (n, 17)
            buf[pre + "alive"] = alive.numpy()
            buf[pre + "expected"] = expected.numpy()
            buf[pre + "landed"] = (st.pos[:, 0] == c["position"][:, -1]).all(-1).numpy()
            buf[pre + "ground"] = Q.terrain(reader, st.p, st.v, CPU)
            buf[pre + "movement"] = torch.stack(
                [
                    h(st.p, st.v, torch.full((n,), a, dtype=torch.long)).exp()[
                        :, h.index(torch.zeros(1, 2))[0]
                    ]
                    for a in (1, 2, 3, 4)
                ],
                1,
            ).numpy()
            buf[pre + "err"] = (st.p - actual.p[:, -1]).square().mean(-1).numpy()
        buf["real_ground"] = Q.terrain(reader, actual.p[:, -1], actual.v[:, -1], CPU)
        buf["real_movement"] = torch.stack(
            [
                h(actual.p[:, -1], actual.v[:, -1], torch.full((n,), a, dtype=torch.long)).exp()[
                    :, h.index(torch.zeros(1, 2))[0]
                ]
                for a in (1, 2, 3, 4)
            ],
            1,
        ).numpy()
        save(name, **buf)
        print(left + n, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
