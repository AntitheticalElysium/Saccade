"""Probe process-local kernel selections by reproducing archived controls, independently of treatment outcomes."""

import sys, json
import numpy as np
import torch
from .core import OUT, B, World, live, old, dump
from saccade import data as D


def configure(siso, angle, ss=2, ast=2):
    from mamba_ssm.ops.triton.mamba3.mamba3_siso_fwd import mamba3_siso_fwd_kernel
    from mamba_ssm.ops.triton.mamba3.angle_dt import angle_dt_fwd_kernel

    for kernel, warps in [(mamba3_siso_fwd_kernel, siso), (angle_dt_fwd_kernel, angle)]:
        if not hasattr(kernel, "study_candidates"):
            kernel.study_candidates = list(kernel.configs)
        kernel.configs = [
            next(
                c
                for c in kernel.study_candidates
                if c.num_warps == warps
                and c.num_stages == (ss if kernel is mamba3_siso_fwd_kernel else ast)
                and getattr(c, "maxnreg", None) is None
            )
        ]
        kernel.cache.clear()


@torch.no_grad()
def check(seed):
    torch.set_num_threads(2)
    free, tot = torch.cuda.mem_get_info()
    assert free > 1600 * 2**20
    torch.cuda.set_per_process_memory_fraction(940 * 2**20 / tot)
    w = World(seed, "native")
    items = json.load(open(B.BANK / "panels.json"))["panels"]["ordinary"]["items"][:32]
    items = sorted(items, key=lambda r: r["length"])[:4]
    eps = {e.key: e for e in D.load_split(w.cfg)["dev"]}
    g = live.gather(w, [eps[x["key"]] for x in items], [0] * 4, 160, old.seedof("ordinary", 0, "fix"))
    old_rows = dict(np.load(B.OUT / f"dream_{seed}_ordinary.npz"))
    fresh = dict(np.load(OUT / f".parts/dream_{seed}_ordinary/0.npz"))
    rows = []
    sweep = "--stages" in sys.argv
    configs = (
        [
            (4, angle, ss, a)
            for ss, a in ((1, 1), (3, 3), (1, 2), (2, 1), (3, 2), (2, 3), (1, 3), (3, 1))
            for angle in (2, 4)
        ]
        if sweep
        else [
            (s, a, 2, 2) for s, a in [(4, 4), (2, 4), (8, 4), (4, 2), (4, 8), (2, 2), (2, 8), (8, 2), (8, 8)]
        ]
    )
    for siso, angle, ss, ast in configs:
        configure(siso, angle, ss, ast)
        state = w.prefix(g, 128, old.seedof("ordinary", 0, "warm"))
        a = g["prev_action"][:, 128:129]
        step = w.sampled_step(state, a, old.seedof("ordinary", 0, 0, 0, "motion"))
        assert np.array_equal(step[:, 0].cpu().numpy(), old_rows["step"][:4])
        _, _, rgb, o, _ = w.generate(
            state, g, 128, step, old.seedof("ordinary", 0, 0, 0, "dream"), quality=True
        )
        truth = (
            g["frames"][:, 128].reshape(4, 9, 7, 9, 7, 3).transpose(2, 3).reshape(4, 81, 147)[:, :63].float()
            / 127.5
            - 1
        )
        errors = (rgb - truth).square().mean(-1).cpu().numpy().mean(1)
        match = lambda rows: bool(np.array_equal(errors, rows["native_rgb"][:4]))
        item = dict(
            siso=siso,
            angle=angle,
            ss=ss,
            ast=ast,
            archive=match(old_rows),
            fresh=match(fresh),
            errors=errors.tolist(),
        )
        print(item, flush=True)
        rows.append(item)
        dump(OUT / f"kernel_check_{seed}{'_stages' if sweep else ''}.json", rows)
        if any(q["archive"] for q in rows) and any(q["fresh"] for q in rows):
            break


if __name__ == "__main__":
    check(int(sys.argv[1]))
