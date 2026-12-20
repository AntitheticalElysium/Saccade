"""Training-only ability check. Fit the actual eye teacher on a tiny, fixed set of genuine moments."""

import torch, numpy as np
from net import ROOT, RUN, M, gen, save, ckpt
from agent import Actor, Execution, Selector, randomness
from importlib import import_module
from coach import teach, merge, credit_loss, random_teacher
from continue_world import D, labels, targets
from evaluate import load
import sys


def check():
    torch.set_num_threads(2)
    cpu = torch.device("cpu")
    M.FunctionalMamba3.forward = import_module(
        "artifacts.experiments.20261119_increment_localization.localize"
    ).mamba3_cpu
    m, nets, _, step = load("motors", cpu)
    eps = D.load_split(m.cfg)["train"]
    off, exo, cmds = labels("train", eps)
    # Fixed sliver of TRAIN episodes. No DEV metrics or selection by attainable benefit.
    games = [i for i in np.random.default_rng(30722).permutation(len(eps)) if eps[i].T >= 34][:12]
    cuts = []
    nexts = []
    elite = []
    uids = []
    B = len(games)
    with torch.no_grad():
        torch.manual_seed(46611)
        head = Selector("11", ckpt(), cpu)
        actor = Actor(m, nets, head, cpu, share=0.8)
        engine = Execution(actor, B, False)
        rec = [[(e, i + 1, t, 1, 1) for t in range(34)] for i, e in enumerate(games)]
        chunk = D.gather(eps, rec, sensor=m.cfg["memory"]["sensor"])
        for t in range(34):
            fields = [
                torch.tensor(chunk[k][:, t])
                for k in (
                    "frames",
                    "reward",
                    "terminated",
                    "action",
                    "first",
                    "episode",
                    "position",
                    "prev_action",
                    "ts",
                )
            ]
            idx = torch.arange(B) if t in (11, 22, 32) else None
            *_, snap, place = engine.advance(*fields, randomness(B, 45121 + t, cpu), idx)
            if idx is not None:
                cuts.append(snap)
                elite.extend(~exo[off[games] + t])
            if t in (12, 23, 33):
                nexts.append(tuple(f.clone() for f in (fields[0], fields[1], fields[2], fields[6], place)))
        parts = merge(cuts)
        other = merge(nexts)
        expert = torch.tensor(elite)
        w, p, eps = random_teacher(len(expert), 8, 9127, cpu)
        y, z = teach(actor, parts, other, w, p, eps)
        signal = y[expert, :, 2].std(1)
        head.norm_motor.fill_(float(signal.square().mean().sqrt().clamp_min(0.01)))
    params = [v for k, v in head.named_parameters() if not k.startswith("raw.")]
    opt = torch.optim.AdamW(params, lr=0.0003, weight_decay=0.05)
    sizes = []
    for i in range(192):
        head.zero_grad(set_to_none=True)
        obj, b = credit_loss(head, y, z, w, expert)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if i in (0, 7, 63, 191):
            sizes.append([i, b["motor_mse"], b["predict"]])
    assert not any(v.grad is not None for v in actor.bodies["revise"].parameters())
    print("calibration", step, int(expert.sum()), signal.mean().item(), sizes, flush=True)
    save(
        "teacher_train",
        dict(
            world_step=step,
            n=len(expert),
            demonstrations=int(expert.sum()),
            std=float(signal.mean()),
            steps=sizes,
        ),
    )
    assert sizes[-1][1] < sizes[0][1]


if __name__ == "__main__":
    check()
