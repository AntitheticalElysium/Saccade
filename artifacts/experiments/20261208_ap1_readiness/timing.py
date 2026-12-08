"""Measure AP1 updates through the real trainer from matched disposable states."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import shutil
import time

import torch

from saccade import gaze_credit, model as M, train as TR

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "20261205_ap1_canonical_preflight/run/qualified_controller/split"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=int, choices=(64, 256))
    parser.add_argument("variant", choices=("baseline", "view", "no_checkpoint", "partial"))
    parser.add_argument("--updates", type=int, default=6)
    parser.add_argument("--order", default="a")
    args = parser.parse_args()
    torch.set_num_threads(2)
    state = torch.load(SOURCE / "ckpt_03.pt", map_location="cpu", weights_only=False, mmap=True)
    cfg = state["cfg"]
    cfg["p1"]["frames"] = 25_600_000
    cfg["p1"]["activation_checkpointing"] = args.variant != "no_checkpoint"
    cfg["edm"]["shortcut"]["bootstrap_start"] = 0
    settings = cfg["fixation"]["predictive_eye"]
    settings.update(label_interval=4096, sites=16, head_steps=4)
    state["fixation_controller"]["settings"] = settings
    state["fixation_controller"]["rung"] = 4
    # The source is a synthetic publication/restart fixture. Use neutral joint
    # labels here so the old reward-only label semantics never enter the test.
    eye = state["fixation_controller"]
    eye["credit_targets"] = gaze_credit.CREDIT_TARGETS
    eye["anchor"] = tuple(torch.zeros_like(part) for part in eye["anchor"])
    state["state"]["next_ckpt"] = 1
    state["provenance"] = TR.run_provenance(cfg)
    out = HERE / "run" / f"{args.steps}_{args.variant}_{args.order}"
    out.mkdir(parents=True, exist_ok=False)
    TR.atomic_checkpoint(state, out / "latest.pt")
    for name in ("predictive_gaze.bin", "predictive_gaze.jsonl"):
        shutil.copyfile(SOURCE / name, out / name)
    if args.variant == "view":
        test = import_module("artifacts.experiments.20261206_saccade_cpu_cost.window_attention")
        M.Block.dense_time = test.dense_time
    if args.variant == "partial":
        # Local diagnostic only. The module-level checkpoint call receives
        # a closure over the block, its arguments and the place-memory hook.
        checkpoint = M.checkpoint
        direct = set()

        def keep_temporal_and_late_spatial(function, *inputs, **kwargs):
            defaults = function.__defaults__
            block = defaults[0] if defaults else None
            if isinstance(block, M.Block) and not block.temporal:
                if len(direct) < 2:
                    direct.add(block)
                if block in direct:
                    return function(*inputs)
            return checkpoint(function, *inputs, **kwargs)
        M.checkpoint = keep_temporal_and_late_spatial
    original_step = torch.optim.AdamW.step
    result = {"steps": args.steps, "variant": args.variant}
    step = 0

    def sample(opt,*pos,**kw):
        nonlocal step
        if step in (0,args.updates-1):
            record = [p.grad.detach().float().cpu() if p.grad is not None else None
                      for group in opt.param_groups for p in group["params"]]
            torch.save(record,out / ("grad_first.pt" if not step else "grad_last.pt"))
        step += 1
        return original_step(opt,*pos,**kw)
    torch.optim.AdamW.step = sample
    del state
    began = time.perf_counter()
    try:
        TR.p1(cfg, 19, out, updates=3+args.updates, steps=args.steps, n_episodes=48,
              checkpoints=False, log_every=1)
    finally:
        result["seconds"] = time.perf_counter()-began
        result["peak_gib"] = torch.cuda.max_memory_allocated()/2**30
        (out / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
