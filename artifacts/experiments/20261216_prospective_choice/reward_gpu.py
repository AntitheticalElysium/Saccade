"""CUDA replication with within-action controls. Intervene on input tokens only."""

from .lab import np, torch, T, S, D, W, ST, make, measure, save, write
import sys


def controls(q, L, src, off):
    # control1 closest neutral, 2 before, 3 after, 4 successful unpaid.
    neg = np.full((len(q), 2, 4), -1, int)
    for i, (e, u, v, s, t) in enumerate(q):
        for j, (cmd, kind, award, at) in enumerate(((7, 4, u, s), (9, 12, v, t))):
            step = np.arange(at - 96)
            st = step + src[e]
            move = L["t_action"][off[e] + step] == cmd
            zero = L["t_reward"][off[e] + step] == 0
            unpaid = (L["s_ach"][st + 1] == L["s_ach"][st]).all(-1)
            eligible = move & zero & unpaid & (step != award)
            present = L["s_view"][st].reshape(len(st), 63) == kind
            after = L["s_view"][st + 1].reshape(len(st), 63) == kind
            success = (after & ~present)[:, [30, 32, 22, 40]].any(1)
            for k, sel in enumerate([True, step < award, step > award, success]):
                options = np.where(eligible & sel)[0]
                if len(options):
                    neg[i, j, k] = options[np.argmin(abs(options - award))]
    return neg


@torch.no_grad()
def run(smoke):
    m, cfg, _ = make()
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    ep = S.episodes(L)
    src = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()[:-1]]
    off = src - np.arange(len(src))
    tape = np.load(W / "s1/results.samples.npz")["gaze_history"].astype(int)
    b = m.belief
    dev = torch.device("cuda")
    out = {}
    scores = {}
    for split in ["cross", "failed"]:
        cpu = dict(np.load(ST / (split + ".npz")))
        table = cpu["query"][: 6 if smoke else None]
        neg = controls(table, L, src, off)
        vals = []
        for start in range(0, len(table), 6):
            q = table[start : start + 6]
            r = neg[start : start + 6]
            n = len(q)
            B = 13
            state = m.record.zero(n, dev)
            carry = b.initial(n * B, dev)
            last = q[:, 3:].max(1) + 1
            ans = np.full((n, 2, B, 2), np.nan)
            for lo in range(0, max(last), 32):
                steps = np.arange(lo, min(lo + 32, max(last)))
                recs = [
                    [(int(e), j + 1, int(t), *tape[src[e] + t]) if t < last[j] else None for t in steps]
                    for j, e in enumerate(q[:, 0])
                ]
                c = T.tensors(D.gather(ep, recs, sensor=cfg["memory"]["sensor"]), dev)
                obs = m.perception(c["frames"], c["fixation"])
                _, rs = m.record.scan(obs.p, c["first"], state)
                state = rs[:, -1].clone()

                def stack(x):
                    return x[:, None].expand(-1, B, *x.shape[1:]).clone()

                rew, act = stack(c["reward"]), stack(c["action"])
                for j in range(2):
                    rew[:, 1 + j] -= torch.as_tensor(
                        steps[None, :] == (q[:, j + 1, None] + 1), device=dev
                    ).float()
                    for k, times in [(3 + j, q[:, j + 1])] + [(5 + 2 * k + j, r[:, j, k]) for k in range(4)]:
                        mask = torch.as_tensor(steps[None, :] == times[:, None], device=dev)
                        act[:, k].masked_fill_(mask, 0)
                tok = b.tokens(
                    *(
                        x.flatten(0, 1)
                        for x in (stack(b.percept_embed(obs, rs)), rew, stack(c["terminated"]), act)
                    )
                )
                y, carry = b(tok, carry)
                for j in range(2):
                    ix, t = np.where(steps[None, :] == q[:, 3 + j, None])
                    if len(ix):
                        assert (act[ix, 0, t] == (7 if j == 0 else 9)).all()
                        zz = y[:, 1::2].unflatten(0, (n, B))[ix, :, t]
                        p = m.outcome.bin_logp(m.outcome.features(zz, None)).exp()
                        ans[ix, j, :, 0] = p[..., m.outcome.bin_value >= 0.5].sum(-1).cpu().numpy()
                        ans[ix, j, :, 1] = (p * m.outcome.bin_value).sum(-1).cpu().numpy()
            assert np.isfinite(ans).all()
            vals.append(ans)
            if start % 30 == 0:
                print(split, start + n, torch.cuda.max_memory_allocated() / 2**30, flush=True)
        z = np.concatenate(vals)
        scores[split] = (table, z)
        row = {}
        e = table[:, 0]

        def get(k):
            return z[:, [0, 1], [k, k + 1], 0]

        def opposite(k):
            return z[:, [0, 1], [k + 1, k], 0]

        diff = abs(z[:, :, :5] - cpu["pred"][: len(z)])
        row["gpu_abs_cpu"] = dict(mean=diff.mean(), maximum=diff.max())
        for name, role in [("reward", 1), ("command", 3)]:
            row[name] = measure(e, get(role), y=opposite(role))
        for k, name in enumerate(["nearest", "before", "after", "placed"]):
            valid = neg[:, :, k] >= 0
            row[name] = dict(
                command=measure(e, get(3), valid, get(5 + 2 * k)),
                neutral=measure(e, get(5 + 2 * k), valid, z[:, :, 0, 0]),
                intact=measure(e, z[:, :, 0, 0], valid),
                reward=measure(e, get(1), valid, z[:, :, 0, 0]),
            )
        out[split] = row
        print(split, row["reward"], row["nearest"], flush=True)
        if not smoke:
            save("gpu_" + split, query=table, control=neg, pred=z)
    q, z = scores["cross"]
    qq, w = scores["failed"]
    if not smoke:
        vals = z[np.array([np.where(q[:, 0] == e)[0][0] for e in qq[:, 0]])]

        def contrast(x, k):
            return x[:, [0, 1], [k, k + 1], 0] - x[:, [0, 1], [k + 1, k], 0]

        for k in (1, 3):
            out["contrast_" + str(k)] = measure(qq[:, 0], contrast(vals, k), y=contrast(w, k))
        write("reward", out)


if __name__ == "__main__":
    run("--smoke" in sys.argv)
