"""Marginalize both outcome heads in matched histories, isolating the very last acuity choice."""

from .lab import D, M, W, T, torch, np, save, data, make, write, measure
import sys
import time

DEV = torch.device("cuda")


def observation(z):
    return z["gaze_history"].astype(int)


def probs(model, states):
    head = model.outcome
    result = []
    for x in states.split(128):
        f = head.features(x, None)
        r = head.bin_value
        p = head.bin_logp(f).exp()
        negative = p[:, r < 0].sum(1)
        stop = (-head.cont_logit(f[:, None].expand(-1, len(r), -1), r[None].expand(len(x), -1))).sigmoid()
        result.append(torch.stack([negative, (p * stop).sum(1)], 1))
    return torch.cat(result)


@torch.no_grad()
def run():
    model, cfg, split = make()
    ep = split["dev"]
    b = model.belief
    z = data("s1_outcomes")
    sources = [
        W / "s1/results.samples.npz",
        W.parents[1] / "experiments/20261216_s1_dissection/run/s1_uniform/results.samples.npz",
    ]
    tapes = [observation(np.load(f)) for f in sources]
    st = D.frame_offsets(ep)
    q = z["ep"]
    t = z["t"] - 1
    table = np.full((len(q), 4, 2), np.nan)
    times = {e: np.flatnonzero(q == e) for e in np.unique(q)}
    goal = {e: t[j].max() + 1 for e, j in times.items()}
    order = sorted(times, key=goal.get)
    tic = time.time()
    for start in range(0, len(order), 16):
        group = order[start : start + 16]
        n = len(group)
        state = model.record.zero(n, DEV)
        carry = [b.initial(n, DEV) for _ in range(2)]
        lane = np.concatenate([np.full(len(times[e]), i) for i, e in enumerate(group)])
        chosen = np.concatenate([times[e] for e in group])
        horizon = max(goal[e] for e in group)
        for lo in range(0, horizon, 32):
            steps = np.arange(lo, lo + 32)
            recs = [
                [(int(e), i + 1, int(j), *tapes[0][st[e] + j]) if j < goal[e] else None for j in steps]
                for i, e in enumerate(group)
            ]
            c = T.tensors(D.gather(ep, recs, sensor=cfg["memory"]["sensor"]), DEV)
            alt = torch.tensor(
                np.stack([tapes[1][st[e] + np.minimum(steps, goal[e] - 1)] for e in group]), device=DEV
            )
            current = model.perception(c["frames"], c["fixation"])
            g = model.perception.sharp(M.crop(c["frames"], alt).flatten(0, 1)).unflatten(0, (n, 32))
            swapped = M.Percept(current.p, g, current.v, alt)
            _, rs = model.record.scan(current.p, c["first"], state)
            state = rs[:, -1].clone()
            tokens = [
                b.tokens(b.percept_embed(o, rs), *(c[k] for k in ("reward", "terminated", "action")))
                for o in (current, swapped)
            ]
            use = (t[chosen] >= lo) & (t[chosen] < lo + 32)
            idx = chosen[use]
            ix = lane[use]
            j = t[idx] - lo
            for which in range(2):
                x = tokens[which]
                y, new = b(x, carry[which])
                if len(idx):
                    # Reproduce the current prefix for each intervention. Select the corrected state after the command and before the outcome.
                    values, control = [], []
                    for p in range(0, len(idx), 48):
                        rows = ix[p : p + 48]
                        where = j[p : p + 48]
                        sub = M.carry_rows(carry[which], torch.as_tensor(rows, device=DEV))
                        vary = x[rows].clone()
                        vary[np.arange(len(rows)), 2 * where] = tokens[1 - which][rows, 2 * where]
                        base, _ = b(x[rows], sub)
                        control.append(base[np.arange(len(rows)), 2 * where + 1])
                        out, _ = b(vary, sub)
                        values.append(out[np.arange(len(rows)), 2 * where + 1])
                    table[idx, which] = probs(model, torch.cat(control)).cpu().numpy()
                    table[idx, which + 2] = probs(model, torch.cat(values)).cpu().numpy()
                carry[which] = new
        if start % 128 == 0:
            print(start, len(order), time.time() - tic, torch.cuda.max_memory_allocated() / 2**30)
    assert np.isfinite(table).all()
    same = (tapes[0][st[q] + t] == tapes[1][st[q] + t]).all(1)
    print("equal last", same.sum(), np.max(abs(table[same, :2] - table[same, 2:])))
    np.testing.assert_array_equal(table[same, :2], table[same, 2:])
    save("expected", scores=table, same=same)
    report()


def report():
    z = data("s1_outcomes")
    v = data("expected")
    s = v["scores"]
    e = z["ep"]
    info = dict(equal=int(v["same"].sum()), max_error=abs(s[v["same"], :2] - s[v["same"], 2:]).max())
    for j, k in enumerate(["negative_reward", "death"]):
        truth = z[k].astype(float)
        y = s[:, :, j]
        out = {}
        for t, cond in enumerate(["all", "zombie", "skeleton", "arrow", "night"]):
            sel = z[f"mask{t}"]
            out[cond] = {
                name: measure(e, y[:, i], sel, truth)
                for i, name in enumerate(["eye", "uniform", "uniform_last", "eye_last"])
            }
            out[cond].update(
                vs_uniform=measure(e, y[:, 0], sel, y[:, 1]),
                last_on_uniform=measure(e, y[:, 3], sel, y[:, 1]),
                last_on_eye=measure(e, y[:, 0], sel, y[:, 2]),
                prior_at_uniform=measure(e, y[:, 2], sel, y[:, 1]),
                prior_at_eye=measure(e, y[:, 0], sel, y[:, 3]),
                brier=measure(e, (y[:, 0] - truth) ** 2, sel, (y[:, 1] - truth) ** 2),
            )
        info[k] = out
        print(k, [out["all"][key]["mean"] for key in ["eye", "uniform", "uniform_last", "eye_last"]])
    write("expected", info)


if __name__ == "__main__":
    report() if "--report" in sys.argv else run()
