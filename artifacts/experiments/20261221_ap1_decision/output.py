"""Same step budget as the intervention inside Mamba, using its forecast-only feature instead."""

import inside as I
from inside import torch, DEV, np, R, cache, sys, json, setup, guard, Correction, T, M, F, score
from pathlib import Path
from alternate import stats
import time


def data(m, lo, hi):
    arr = np.concatenate([np.load(cache / f"state_{g}.npy", mmap_mode="r") for g in range(lo, hi)])
    obs = [I.observations(g) for g in range(lo, hi)]
    t = lambda k: torch.tensor(np.concatenate([q[k] for q in obs]), device=DEV)
    r = t("reward").float()
    return torch.from_numpy(arr), t("life").long(), r, t("done").bool(), m.outcome.bin_of(r)


def run(m, net, data, arm, mode, opt=None, e=0):
    H, L, R, D, Y = data
    ids = np.arange(len(H)) if opt is None else np.random.default_rng(e + 5401).permutation(len(H))
    first = L != F.pad(L[:, :-1], (1, 0), value=-1)
    result = []
    for i in range(0, len(ids), 12):
        if not i % 72:
            guard()
        rows = ids[i : i + 12]
        carry = None
        costs = []
        for j in range(0, 5000, 128):
            sl = slice(j, j + 128)
            h = H[rows, sl].to(DEV, dtype=torch.float)
            x = net.n(h)
            q, k = net.query(x).softmax(2), net.key(x).softmax(2)
            evidence, carry = I.receive(q, k, Y[rows, sl], first[rows, sl], arm, carry, mode)
            msg = net.read(torch.cat([x, 16 * ((evidence + 1.0e-9).sqrt() - np.sqrt(1.0e-9))], 2))
            pred = h if mode == "base" else h + msg
            y = R[rows, sl]
            with T.autocast(DEV, m.cfg):
                a = m.outcome.reward_logp(pred, y)
                b = F.logsigmoid(m.outcome.cont_logit(pred, y).float() * torch.where(D[rows, sl], -1.0, 1.0))
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss = -(a + b).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            costs.append(torch.stack([a, b], 2).detach())
        result.append(torch.cat(costs, 1).cpu().numpy())
    return np.concatenate(result)


def main():
    setup()
    m = I.model("control", DEV)
    tr = data(m, 28, 37)
    dev = data(m, 37, 41)
    I.D = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
    alt = data(m, 9, 13)
    varied = np.asarray(
        [bool(r) for g in range(9, 13) for r in json.load(open(I.D / f"batch{g}.json"))["rules"]]
    )
    tic = time.time()
    for seed in [53782, 53783, 53784]:
        for arm in ("all", "none", "pooled"):
            f = cache / f"output_{arm}_{seed}.npz"
            if f.exists():
                continue
            torch.manual_seed(seed)
            net = Correction().to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
            log = []
            for e in range(3):
                x = run(m, net, tr, arm, "intact", opt, e)
                log.append(x.mean((0, 1)).tolist())
                print("trained", seed, arm, e, log[-1], round(time.time() - tic, 1), flush=True)
            assert not any(v.grad is not None for v in m.parameters())
            d = {}
            with torch.no_grad():
                for label, pack in [("dev", dev), ("alt", alt)]:
                    for mode in ["intact", "cut", "deny", "base"] if arm == "all" else ["intact"]:
                        a = run(m, net, pack, arm, mode)
                        assert np.isfinite(a).all()
                        d[label + "_" + mode] = a
                    if arm == "all":
                        sel = pack[1].cpu().numpy() == 1
                        np.testing.assert_allclose(
                            d[label + "_intact"][sel], d[label + "_cut"][sel], rtol=0, atol=2e-4
                        )
            np.savez_compressed(f, **d, curve=log)
            torch.save(net.state_dict(), cache / f"output_{arm}_{seed}.pt")
    for label in ("dev", "alt"):

        def entry(arm, mode="intact"):
            return np.stack(
                [
                    np.load(cache / f"output_{arm}_{seed}.npz")[label + "_" + mode]
                    for seed in [53782, 53783, 53784]
                ]
            )

        x = {k: entry(k) for k in ("all", "none", "pooled")}
        for mode in ("cut", "deny", "base"):
            x[mode] = entry("all", mode)
        tbl = {k: v.sum(3) for k, v in x.items()}
        for k in ("none", "pooled", "deny", "base", "cut"):
            for n, fn in [
                ("joint", lambda z: z.sum(3)),
                ("reward", lambda z: z[:, :, :, 0]),
                ("cont", lambda z: z[:, :, :, 1]),
            ]:
                tbl["all-" + k + "_" + n] = fn(x["all"] - x[k])
        if label == "dev":
            score(tbl, "output")
        else:
            stats(tbl, alt[1].cpu().numpy() - 1, varied, "other_output")
        print("forecast", label, tbl["all-none_joint"].mean((1, 2)), flush=True)


if __name__ == "__main__":
    main()
