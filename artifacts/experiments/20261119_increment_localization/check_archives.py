"""Compare current CPU inference with each checkpoint's pinned model source."""
import json

import numpy as np
import torch

from . import localize as L, provenance as P


@torch.no_grad()
def main():
    bank = np.load(L.HERE / "bank.npz")
    i = int(np.flatnonzero(bank["kind"] == "coal_1")[0])
    row, endpoints = bank["rows"][i], bank["endpoints"][i]
    conditions = [(L.NOOP, 0), (L.DO, 0), (L.NOOP, 1), (L.DO, 1)]
    result = {}
    for world in ("f4", "hud"):
        current, cfg, _ = L.load(world, 10)
        state = torch.load(L.EXP / L.RUNS[world] / "run/ckpt_10.pt", mmap=True,
                           map_location="cpu", weights_only=False)
        name = "saccade/model.py"
        revision, source = P.resolve(state["provenance"]["git_commit"], name,
                                     state["provenance"]["source_sha256"][name])
        old_code = P.archived_module("frozen_" + world, source)
        old = old_code.M0(cfg).eval().requires_grad_(False)
        old.load_state_dict(state["model"])

        def run(model):
            h, a, r, d, fix, _ = L.history_frames(model, cfg, row, endpoints)
            bp, bn = L.belief_tape(model, h, a, r, d, None)
            out = L.physical(model, cfg, h, a, fix, bp, bn, None, None, conditions,
                             torch.Generator().manual_seed(6111903+i), False)
            return h.parts()[0], bn, *out

        a, b = run(current), run(old)
        result[world] = {"revision": revision, "max_abs": dict(zip(("periphery", "belief_memory", "first", "final"),
                         (float((x-y).abs().max()) for x,y in zip(a,b))))}
        print(world, result[world], flush=True)
    (L.HERE / "ARCHIVE_CHECK.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
