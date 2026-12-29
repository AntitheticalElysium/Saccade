"""The second study files the markers itself and asks in blocks. Preserve both changes."""

import time
import hashlib
import sys
import torch
import numpy as np

from transfer import D, ingredients, T
from xfer_score import main as table

src = D.OUT / "block_source.py"
ckpt = D.OUT / "block.pt"
import block_math as U  # noqa: E402

U.DEV = "cpu"
assert (
    not src.exists()
    or hashlib.sha256(src.read_bytes()).hexdigest()
    == "1a2a1cf52729ab91103e774adde15ee3346d11be3dcb0baf0aaa4fc32fdb1bc7"
)
assert (
    hashlib.sha256(ckpt.read_bytes()).hexdigest()
    == "232da81b1579352b315c7220041de74192077a606219015368837e227858859e"
)
SLOTS, CELLS = 2048, 24
MODES = [
    "oracle",
    "estimated",
    "points",
    "appearance",
    "estimated-clean",
    "oracle-clean",
    "command",
    "camera",
]


@torch.inference_mode()
def run(mode):
    dest = D.OUT / f"walk-{mode}-4000-{SLOTS}-{CELLS}.npz"
    assert mode in MODES and not dest.is_file()
    start = time.monotonic()
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    net = U.Where().eval()
    net.load_state_dict(ck["nets"][4000])
    eye = T.Eye(ck["eye"]).eval()
    u, rgb, stats, rel, ok, scale = ingredients(mode)
    m, s = ck["spread"]
    look = (torch.stack([eye(q, z.float()).half() for q, z in zip(rgb, stats)]) - m.half()) / s.half()
    b, t = look.shape[:2]
    blank = torch.zeros(b, t, 3, dtype=torch.float64)
    episode = U.Lives(dict(look=look, rel=rel, solid=ok), torch.arange(b), blank, u)
    pr = torch.zeros_like(blank)
    trust = torch.zeros(b, t, 2)
    sigma = torch.zeros(b, t, 2)
    dice = torch.Generator().manual_seed(29)
    while episode.s < t - 1:
        n = min(64, t - 1 - episode.s)
        z = episode.stretch(net, SLOTS, CELLS, n, None, True, dice)
        # Its former training target is inaccessible, and would be blank.
        z.pop("true")
        got = []
        for g in torch.arange(b).split(2):
            prev = None if episode.judge is None else [h[:, g].contiguous() for h in episode.judge]
            outs, nxt = net(
                z["x0"][g],
                z["P0"][g],
                z["u"][g],
                (z["rel"][g], net.code(z["look"][g]), z["on"][g]),
                (z["m"][g], net.code(z["mlook"][g]), z["a"][g], z["ok"][g], z["bulk"][g]),
                prev,
            )
            got.append((outs[-1], nxt))
        out = [torch.cat(g) for g in zip(*(x[0] for x in got))]
        states = [torch.cat(g, 1) for g in zip(*(x[1] for x in got))]
        pr[:, episode.now, :2] = out[2][..., :2].double() + episode.mid
        pr[:, episode.now, 2] = out[2][..., 2].double()
        trust[:, episode.now] = out[4]
        sigma[:, episode.now] = torch.stack(
            [(out[1][..., 0, 0] + out[1][..., 1, 1]) / 2, out[1][..., 2, 2]], -1
        ).sqrt()
        episode.lived(out, states)
        if episode.s % 256 == 0 or n != 64 or episode.s == 64:
            print(mode, episode.s, round(time.monotonic() - start, 2), flush=True)
    assert torch.isfinite(episode.path).all() and torch.isfinite(sigma).all()
    with dest.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(
            f,
            post=episode.path.numpy(),
            prior=pr.numpy(),
            sigma=sigma.numpy(),
            dead=T.count(blank[:, 0], u.double()).numpy(),
            scale=scale,
            trust=trust.numpy(),
        )
    dest.with_suffix(".partial").replace(dest)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        if label == "report":
            table(MODES, 4000, SLOTS, CELLS)
        else:
            run(label)
