"""Diagnostic only. Can the exact extra branch transmit an earlier fixation into today's window rankings?"""

from pathlib import Path
import sys, json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "20261219_phase4"))
sys.argv.append("--cpu")
from query import Ask, Tape


# Use real causal tapes and earlier fixes. No new input indicating which entry matters.
def trials(role, norm):
    d = Tape(role, norm)
    idx = np.flatnonzero(d.rows[:, 1] >= 37)
    t = d.end[idx] - 6
    j = t[:, None] + torch.arange(-31, 1)
    # Reproduce Tape.history for the last 32 legal addresses.
    ph = (d.pos[j + 1] - d.pos[t + 6, None]) @ d.W.T
    info = torch.cat(
        [
            torch.nn.functional.one_hot(d.a[j], 17),
            d.out[j],
            ((t[:, None] + 5 - j).float().log() / 6)[..., None],
            ph.cos(),
            ph.sin(),
        ],
        -1,
    )
    xy = np.load(ROOT.parent / "20261219_phase4/run" / f"metadata_{role}.npz")["fix"]
    out = torch.tensor(xy[j.numpy(), 1], dtype=torch.long)
    assert torch.equal(d.ev[j, ...][..., 832:881].argmax(-1) % 7 + 1, out)
    return (
        d.rows[idx, 0],
        d.rows_for(idx),
        (d.ev[j], d.ev[j + 1], info, torch.ones_like(j, dtype=torch.bool)),
        out,
    )


def one(train, test, ix, seed, supplied=False):
    torch.manual_seed(seed)
    m = Ask(True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)

    def forward(d, t, mode="on"):
        x = d[1][t]
        pick = (ix + 16) % 32 if mode == "wrong" else ix
        selected = slice(pick, pick + 1) if supplied else slice(None)
        h = tuple(z[t, selected].float() if z.dtype != torch.bool else z[t, selected] for z in d[2])
        if supplied and mode == "wrong":
            mode = "on"
        y = m(x, h, mode)[:, :, 0].view(-1, 7, 7).mean(1)
        return y[:, -3:].mean(1) - y[:, :3].mean(1)

    col = train[-1][:, ix]
    keep = torch.where(col != 4)[0]
    label = (col > 4).float()
    weight = torch.tensor([(col[keep] < 4).sum() / (col[keep] > 4).sum()])
    for e in range(12):
        m.train()
        for t in keep[torch.randperm(len(keep))].split(96):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                forward(train, t), label[t], pos_weight=weight
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    res = {}
    m.eval()
    with torch.no_grad():
        col = test[-1][:, ix]
        for mode in ["on", "deny", "wrong"]:
            y = torch.cat([forward(test, t, mode) for t in torch.arange(len(col)).split(96)])
            res[mode] = float(0.5 * ((y[col > 4] > 0).float().mean() + (y[col < 4] <= 0).float().mean()))
    print("finished", seed, ix, res, flush=True)
    return dict(seed=seed, lag=int(37 - ix), train=len(keep), test=int((col != 4).sum()), **res)


def run():
    norm = torch.load(
        ROOT.parent / "20261219_phase4/run/model_9123_1.pt", map_location="cpu", weights_only=True
    )["stats"]
    train = trials("train", norm)
    dev = trials("dev", norm)
    supplied = "--supplied" in sys.argv
    res = [one(train, dev, j, seed, supplied) for seed in (9123, 9124, 9125) for j in (31, 0)]
    (ROOT / ("supplied.json" if supplied else "capacity.json")).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    run()
