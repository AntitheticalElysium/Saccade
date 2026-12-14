import json
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D
from saccade import model as M
from saccade import train as T

from .common import OUT, Cue, P


def main(writer, seed, kind, updates):
    torch.set_num_threads(2)
    f = OUT / f"cue_{writer}_{seed}_{kind}.pt"
    if f.exists():
        return
    cfg, m, ref = P.model_for(writer, seed)
    del ref
    torch.manual_seed(8414)
    den = m.denoiser
    cue = Cue(den, kind)
    opt = torch.optim.AdamW(cue.net.parameters(), lr=0.0015, weight_decay=0.001)
    B = 4
    steps = 32
    prefix = 8
    dev = torch.device("cuda")
    eps = D.load_split(cfg)["train"]
    streams = D.Streams(eps, B, prefix, 63371, D.frame_offsets(eps), sensor=cfg["memory"]["sensor"])
    place = den.place.empty(B, prefix, dev)
    carry = m.belief.initial(B, dev)
    cache = torch.zeros(B, prefix + 1, cfg["belief"]["width"], device=dev)
    record = T.initial_record(m, B, prefix, dev)
    old = M.shortcut_loss
    history = []
    start = time.perf_counter()
    for it in range(updates):
        batch = streams.next(steps)
        pos = torch.as_tensor(batch["position"], device=dev)

        def loss(den, x, a, mem, fix, ep, valid, sc, bootstrap, *args, **kwargs):
            # Left prefix is history only. Resets and absent predecessors have no cue.
            prev = torch.cat((torch.zeros_like(x[0][:, :1]), x[0][:, :-1]), 1)
            dt = torch.cat((torch.zeros_like(pos[:, :1]), pos[:, 1:] - pos[:, :-1]), 1)
            ok = valid & torch.cat((torch.zeros_like(valid[:, :1]), valid[:, :-1] & (ep[:, 1:] == ep[:, :-1])), 1)
            cue.prepare(dt, prev.detach(), ok, bootstrap)
            if it == 0 and kind not in ("innovation", "stationary"):
                assert torch.count_nonzero(cue.signal(B)) == 0
            return old(den, x, a, mem, fix, ep, valid, sc, bootstrap, *args, **kwargs)

        boot = np.array([(j + it) % 4 == 0 for j in range(B)])
        opt.zero_grad(set_to_none=True)
        with patch.object(M, "shortcut_loss", loss):
            terms, carry, cache, record, place = T.p1_losses(
                m, batch, carry, cache, None, cfg, boot, 15000 + it, record=record, place=place
            )
        terms["g1"].backward()
        gn = torch.nn.utils.clip_grad_norm_(cue.net.parameters(), 10.0, error_if_nonfinite=True)
        opt.step()
        cue.active = False
        history.append([it + 1, terms["g1"].item(), gn.item()])
        if (it + 1) % 96 == 0:
            print(writer, seed, kind, it + 1, float(np.mean(np.array(history)[-48:, 1])), flush=True)
    torch.save(cue.net.state_dict(), f)
    (OUT / f"train_{writer}_{seed}_{kind}.json").write_text(
        json.dumps(dict(frames=updates * B * steps, seconds=time.perf_counter() - start, history=history))
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
