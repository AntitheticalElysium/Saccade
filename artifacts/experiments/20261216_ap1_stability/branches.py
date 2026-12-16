"""Paired autonomous rollouts, from the same physical history. No simulator state enters the dreams."""

from .base import C, R, OUT, np, output, plans, save, torch
import sys


def repredict(model, c, n):
    obs = model.perception(c["frames"][:, :n], c["fixation"][:, :n])
    rs = model.record.scan(obs.p, c["first"][:, :n], model.record.zero(len(c["frames"]), C.CPU))[1]
    b = model.belief
    y, h = b(
        b.tokens(b.percept_embed(obs, rs), *(c[k][:, :n] for k in ("reward", "terminated", "action"))),
        b.initial(len(rs), C.CPU),
    )
    return y[:, -1:].clone(), h


@torch.no_grad()
def run(draws):
    d = C.Data()
    m, cfg, ctl = C.make()
    E = C.eye(m, ctl, "published")
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    h = C.prior()
    actions = plans(np.load(C.OLD / "stochastic.npz")["actions"])
    specs = [(d.idx[r["key"]], r["offset"]) for r in C.read(C.OLD / "extra_games.json")]
    reverse = "--reverse" in sys.argv
    for start in range(184, 96, -8) if reverse else range(0, 192, 8):
        if reverse and (OUT / f"branch{start - 24:03d}.npz").exists():
            return
        name = f"branch{start:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        original = np.load(C.OUT / f"dream{start:03d}.npz")
        a = actions[start : start + 8]
        np.testing.assert_array_equal(a[:, 0], original["action"])
        c = d.gather(specs[start : start + 8], 111)
        base = R.prefix(m, c, 96, 420000 + 100 * start)
        past = repredict(m, c, 96)
        torch.testing.assert_close(past[0], base.pred, atol=0, rtol=0)
        # The context of the last real observation contains only the previous action.
        # Re-evaluate its last action token to form the counterfactual prior.
        c2 = {**c, "action": c["action"].clone(), "prev_action": c["prev_action"].clone()}
        for k, i in [("prev_action", 96), ("action", 95)]:
            c2[k][:, i] = torch.tensor(a[:, 1, 0])
        alt = R.branch(base)
        alt.pred, alt.carry = repredict(m, c2, 96)
        buf = {}

        def store(tag, pred):
            for k, x in pred.items():
                buf.setdefault(k, {})[tag] = x

        for trial in range(draws):
            for k, (b, u) in enumerate([(base, c), (alt, c2)]):
                for removed, kind in enumerate(["sample", "prior"]):
                    keys = ("mean", "death", "rew", "step", "p", "v")
                    tag = (trial, k, removed)
                    if not trial and not k:
                        store(tag, {j: original[kind + "_" + j] for j in keys})
                        continue
                    state = R.branch(b)
                    rows = []
                    for i in range(15):
                        key = 303000 + start * 1000 + i * 10 + trial * 300000
                        # real-frame branch in R.advance is a diagnostic only. Dummy arguments avoid any future observation.
                        tick = R.advance(m, E, h, state, u, 96 + i, key, kind, state.p, state.v)
                        rows.append(tick)
                    store(tag, {j: torch.stack([r[j] for r in rows], 1).numpy() for j in keys})

        def pack(v):
            return np.stack([v[k] for k in sorted(v)], axis=1).reshape(
                8, draws, 2, 2, *v[(0, 0, 0)].shape[1:]
            )

        out = {k: pack(v) for k, v in buf.items()}
        for k in ["mean", "rew", "death", "step"]:
            np.testing.assert_array_equal(out[k][:, :, :, 0, 0], out[k][:, :, :, 1, 0])
        np.testing.assert_array_equal(out["mean"][:, 0, :, :, 0], out["mean"][:, 1, :, :, 0])
        save(name, **out, act=a, ep=original["ids"])
        output(start + 8)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
