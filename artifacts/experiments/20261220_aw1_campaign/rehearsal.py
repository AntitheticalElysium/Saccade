"""Same labels, same steps. Vary exposure to the initial cohort. CPU, frozen and independent of the GPU job."""

from net import ROOT, RUN, P, OLD, torch, make_eye, ckpt, M, np, save, time
from frozen import raw, arr, split
import gc, sys


def calc(face, name, strategy, seed):
    ticket = f"{name}_{strategy}{seed}"
    fn = RUN / (ticket + ".npz")
    if fn.exists():
        return
    t = time.monotonic()
    torch.manual_seed(seed + 73091)
    eye = make_eye(name)
    opt = torch.optim.AdamW(eye.parameters(), lr=0.0002, weight_decay=0.05)
    tape = np.load(P / f"20261220_eye_decision/run/current{seed}.npz")
    idx = torch.tensor(tape["order"])
    loc = torch.tensor(tape["crops"]).flatten(0, 1)
    init = torch.tensor(np.random.default_rng(seed + 4722).random((608, 49)).argsort(1)[:, :4])
    choice = torch.cat([init, loc], 0)
    x, kv, c = face["train"]
    y = torch.tensor(np.stack([raw("train", "multi")[:, :, 0], raw("train", "visual")], 2)).float()
    mu = x[idx[:608]].float().mean((0, 1))
    sd = x[idx[:608]].float().std((0, 1)).clamp_min(0.02)
    scale = (y[idx[:608]] - y[idx[:608]].mean(1, keepdim=True)).square().mean((0, 1)).sqrt().clamp_min(1.0e-5)

    def batch(s, full):
        j = idx[s]
        q = x[j].float() if full else x[j[:, None], choice[s]].float()
        target = y[j] if full else y[j[:, None], choice[s]]
        pred = eye((q - mu) / sd, None if name == "endpoint" else split(kv[j].float()), c[j])
        return (
            ((pred - pred.mean(1, keepdim=True)) - (target - target.mean(1, keepdim=True)) / scale)
            .square()
            .mean()
        )

    log = []
    for i in range(-1, 473):
        rg = torch.Generator().manual_seed(seed if i < 0 else seed + 20000 + i)
        for j in range(700 if i < 0 else 4):
            opt.zero_grad(set_to_none=True)
            if i < 0:
                loss = batch(torch.randint(608, (32,), generator=rg), True)
            else:
                now = 608 + i * 16 + torch.randint(16, (16,), generator=rg)
                upper = 608 + 16 * i if strategy == "spread" else 608
                seen = torch.randint(upper, (16,), generator=rg)
                loss = (
                    0.5 * (batch(now, False) + batch(seen, True))
                    if strategy == "dense"
                    else batch(torch.cat((now, seen)), False)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(eye.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if i < 0 and j in (3, 699) or i in (159, 319, 472) and j == 3:
                print(ticket, i, j, round(time.monotonic() - t, 2), float(loss.detach()), flush=True)
                log.append([i, j, time.monotonic() - t, float(loss.detach())])

    def scores(data, rows):
        a, b, c = data
        return torch.cat(
            [
                eye((a[j].float() - mu) / sd, None if name == "endpoint" else split(b[j].float()), c[j])
                for j in rows.split(40)
            ]
        )

    with torch.no_grad():
        p = scores(face["dev"], torch.arange(len(face["dev"][0])))
        train = scores(face["train"], idx[:608])
        hold = y[idx[:608]] / scale
        nmse = (train - train.mean(1, keepdim=True) - hold + hold.mean(1, keepdim=True)).square().mean((0, 1)) / (
            hold - hold.mean(1, keepdim=True)
        ).square().mean((0, 1))
    save("rehearsal_" + ticket, dict(elapsed=time.monotonic() - t, nmse=nmse.tolist(), log=log))
    if seed == 9219:
        torch.save(dict(head=eye.state_dict(), mean=mu, std=sd, scale=scale), RUN / f"spread_{name}{seed}.pt")
    np.savez_compressed(fn, scores=p.numpy())


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ck = ckpt()
    m = M.M0(ck["cfg"]).requires_grad_(False)
    m.load_state_dict(ck["model"])
    parts = {}
    for splitname in ("train", "dev"):
        x, kv, prev = [arr(splitname, k) for k in ("x", "kv", "prev")]
        c = m.denoiser.cond(torch.full_like(prev, M.shortcut_code(7, 3, 8)), prev)
        parts[splitname] = x, kv, c
    for seed in [9219] if "--initialize" in sys.argv else [9217, 9218]:
        for mode in ["direct", "endpoint", "late"] if seed == 9219 else ["direct", "endpoint"]:
            for strategy in ["spread"] if seed == 9219 else ["fixed", "spread", "dense"]:
                calc(parts, mode, strategy, seed)
                gc.collect()


if __name__ == "__main__":
    main()
