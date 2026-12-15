"""Reuse the previous TRAIN-only visual calibrator in an isolated folder. Score the learned priors separately."""

from contextlib import ExitStack
from unittest.mock import patch
from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
import numpy as np
from saccade import data as D, model as M, train as T
from .common import folder, load, motion_head, PRIOR_PKG, dump


def refit(seed):
    root = folder(seed, "native")
    assert (root / "done.json").exists()
    with TemporaryDirectory(dir=root) as unused, ExitStack() as patches:
        tmp = Path(unused)
        model = tmp / f"train_ridge_{seed}_96_16"
        model.mkdir()
        (model / "world.pt").symlink_to(root / "world_280.pt")
        (tmp / f"prior_ridge_{seed}.pt").symlink_to(root / "prior_280.pt")
        for name in ("visual_likelihood", "calibrate"):
            mod = import_module(PRIOR_PKG + name)
            patches.enter_context(patch.object(mod, "ORIG", tmp))
            patches.enter_context(patch.object(mod, "OUT", tmp))
            mod.main("ridge", seed)
        for f in tmp.iterdir():
            if f.is_file() and not f.is_symlink():
                f.replace(root / f.name)


@torch.no_grad()
def check(seed, arm):
    root = folder(seed, arm)
    assert (root / "done.json").exists()
    mod = import_module(PRIOR_PKG + "motion")
    cfg = T.load_cfg()
    m = M.Perception(cfg).eval()
    m.load_state_dict(
        {k[11:]: v for k, v in load(root / "world_280.pt").items() if k.startswith("perception.")}
    )
    split = D.load_split(cfg)
    rng = np.random.default_rng(72281)
    rng.choice(len(split["train"]), 288, replace=False)
    dev = [split["dev"][i] for i in rng.choice(len(split["dev"]), 64, replace=False)]
    test, sizes = mod.collect(m, cfg, dev, 384, np.random.default_rng(89271))
    net = motion_head(seed).eval()
    net.load_state_dict(load(root / "prior_280.pt"))
    p, v, cmd, y = test
    lp = net(p.float(), v.float(), cmd)[0]
    match = (y[:, None] == net.protos).all(-1)
    assert match.any(1).all()
    truth = match.long().argmax(1)
    prob = lp.exp()[match]
    chosen = cmd.unique()
    # Classify command families from the fitted training set of the original screen.
    import json
    from .common import OLD

    move_cmd = set(r["action"] for r in json.load(open(OLD / "screen_roots.json")))
    active = torch.tensor([int(x) in move_cmd for x in cmd])
    moving = (y != 0).any(-1)
    report = {"overall": len(cmd), "episodes": len(sizes), "actions": chosen.tolist()}
    for name, mask in [("all", torch.ones_like(active)), ("move", moving), ("blocked", active & ~moving)]:
        report[name] = dict(
            n=int(mask.sum()),
            expected_correct=float(prob[mask].mean()),
            mode_correct=float((lp[mask].argmax(1) == truth[mask]).float().mean()),
            nll=float(-lp[match][mask].mean()),
        )
    dump(root / "motion_test.json", report)
    print(seed, arm, report, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    seed = int(sys.argv[1])
    for arm in sys.argv[2:] or ["native", "spatial"]:
        if arm == "native":
            refit(seed)
        check(seed, arm)
