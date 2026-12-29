"""One short geometry screen. No measurement of simulator error during fitting."""

import argparse
import json
import time

import torch

import data_view as D
from view_model import Local, command_order, fitstep, noisy_instrument


def dataset(mode, device):
    which = ["rgb"]
    if mode in ("instrument", "noisy"):
        which += ["instrument"]
    if mode in ("action", "both"):
        which += ["command"]
    out = {}
    for key in which:
        v = D.load("fit", key)
        if key == "command":
            v = command_order(v)
        if key == "instrument" and mode == "noisy":
            v = noisy_instrument(v, 314)
        out[key] = v.to(device)
    return out


def fit(args):
    if args.gpu:
        torch.cuda.set_per_process_memory_fraction(0.25)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if args.gpu else "cpu"
    path = D.OUT / f"{args.mode}_{args.seed}_{args.n}.pt"
    if path.exists():
        raise RuntimeError("Refusing to repeat an already complete fit")
    t0 = time.time()
    torch.manual_seed(args.seed)
    m = Local(args.mode).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.001)
    gen = torch.Generator(device=device).manual_seed(args.seed * 1009 + 19)
    state = dataset(args.mode, device)
    x = state["rgb"]
    print("fit", args, tuple(x.shape), list(state), sum(v.numel() for v in m.parameters()), flush=True)
    hist = []
    begin = time.monotonic()
    for idx in range(1, args.n + 1):
        lane = torch.randint(len(x), (args.batch,), device=device, generator=gen)
        t = torch.randint(x.shape[1] - 1, (args.batch,), device=device, generator=gen)
        frames = torch.stack([x[lane, t], x[lane, t + 1]], 1).float() / 255
        moves = state["instrument"][lane, t + 1] if "instrument" in state else None
        cmd = state["command"][lane, t] if "command" in state else None
        opt.zero_grad(set_to_none=True)
        loss, stats = fitstep(m, frames, cmd, moves)
        loss.backward()
        g = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = args.lr * min(1.0, (idx + 32) / 100.0, 0.2 + 2 * (1.0 - idx / args.n))
        opt.step()
        if idx <= 3 or idx % 100 == 0 or idx == args.n:
            row = [idx, time.monotonic() - begin, loss.item(), g.item(), *stats.tolist()]
            print(
                "step elapsed loss norm photo overlap scale", *[round(float(v), 5) for v in row], flush=True
            )
            hist.append(row)
    meta = dict(
        args=vars(args),
        streams=list(state),
        history=hist,
        count=sum(p.numel() for p in m.parameters()),
        elapsed=time.time() - t0,
        allocated=(torch.cuda.max_memory_allocated() / 2**20 if args.gpu else 0),
    )
    torch.save({"meta": meta, "state": m.cpu().state_dict()}, path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    (D.HOME / (path.stem + ".json")).write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["instrument", "noisy", "action", "video", "both"])
    p.add_argument("--seed", type=int, default=2401)
    p.add_argument("--n", type=int, default=2400)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--gpu", action="store_true")
    fit(p.parse_args())
