"""Bounded fork of train.p1. Preserve production losses, accumulator and eye. Add detached sensor learning."""

import argparse, inspect, json, time
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from saccade import train as T, model as M, data as D
from .common import HIST
from .common import load, folder, origin, dump, motion_head


def substituted(source, find, replacement):
    if source.count(find) != 1:
        raise RuntimeError("Canonical code changed: " + find)
    return source.replace(find, replacement)


def fixture(seed, root, steps):
    cfg = T.load_cfg()
    start = 12500 - steps
    if (root / "latest.pt").exists():
        return cfg, start
    rng_seed = seed + 171103
    eye = load(origin(seed) / "eye.pt")
    eye.update(
        settings=cfg["fixation"]["predictive_eye"],
        published=eye["candidate"],
        served_version=eye["version"],
        trace_rows=0,
        log_bytes=0,
    )
    ck = load(HIST / "latest.pt")
    split = D.load_split(cfg)
    streams = D.Streams(
        split["train"], 16, 8, rng_seed, D.frame_offsets(split["train"]), cfg["memory"]["sensor"]
    )
    ck.update(
        model=load(origin(seed) / "world.pt"),
        cfg=cfg,
        world_seed=rng_seed,
        streams=streams.state(),
        state=dict(update=start, frames=start * 1024, next_ckpt=1),
        fixation_controller=eye,
        provenance=T.run_provenance(cfg),
    )
    assert not ck["opt"]["state"] and ck["place"]["seen"].numel() == 0
    torch.manual_seed(rng_seed)
    ck["rng"] = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
    T.atomic_checkpoint(ck, root / "latest.pt")
    return cfg, start


class Sensor:
    def __init__(self, seed):
        self.net = motion_head(seed).cuda()
        self.opt = torch.optim.AdamW(self.net.net.parameters(), lr=1.0e-4)
        self.totals = []

    def capture(self, parts, action, episode, valid, place):
        P = place.prefix
        position = place.pos
        delta = (position[:, P:] - position[:, P - 1 : -1]).flatten(0, 1)
        active = (valid[:, P:] & valid[:, P - 1 : -1] & (episode[:, P:] == episode[:, P - 1 : -1])).flatten()
        prev = lambda x: x[:, P - 1 : -1].detach().flatten(0, 1)
        p, v = prev(parts[0]), prev(parts[2])
        cmd = action[:, P:].flatten()
        match = (delta[:, None] == self.net.protos).all(-1)
        target = match.long().argmax(-1)
        logits = self.net(p, v, cmd)[0].float()
        loss = (F.nll_loss(logits, target, reduction="none") * active).sum()
        self.totals.append((loss, active.sum(), (active & ~match.any(1)).sum()))

    def step(self):
        loss, count, unseen = [torch.stack(col).sum() for col in zip(*self.totals)]
        self.totals.clear()
        loss = loss / count.clamp_min(1)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.net.parameters(), 1.0, error_if_nonfinite=True)
        self.opt.step()
        assert not unseen.item()
        return float(loss)


def fit(seed, arm, short, long, tag=None):
    torch.set_num_threads(2)
    root = folder(seed, tag or arm)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "done.json").exists():
        return
    cfg, start = fixture(seed, root, short)
    n = short + long
    stage = load(root / "latest.pt")
    offset = stage["state"]["update"] - start
    if offset:
        assert stage["experiment"] == (seed, arm, short, long)
    learner = None if arm == "plain" else Sensor(seed)
    if learner and offset:
        learner.net.load_state_dict(stage["motion"])
        learner.opt.load_state_dict(stage["motion_opt"])
    del stage
    oldloss = M.shortcut_loss

    def captured(den, x, a, mem, fix, ep, valid, *args, **kw):
        if learner is not None and torch.is_grad_enabled():
            learner.capture(x, a, ep, valid, kw["place"])
        return oldloss(den, x, a, mem, fix, ep, valid, *args, **kw)

    source = inspect.getsource(T.p1)
    source = substituted(
        source,
        "        opt.step()",
        "        sensor_loss = learner.step() if learner else None\n        opt.step()",
    )
    source = substituted(
        source,
        '            rec = {"update": st["update"]',
        '            rec = {"sensor_loss":sensor_loss,"update": st["update"]',
    )
    source = substituted(
        source,
        '        if checkpoints and st["frames"] >= st["next_ckpt"] * every:',
        """        completed = st["update"] - begin_update
        if completed in milestones:
            torch.cuda.synchronize()
            snapshot(model,opt,streams,carry,cache,record,place,controller,st,provenance,completed,log)
            t0, u0 = time.time(), st["update"]
        if checkpoints and st["frames"] >= st["next_ckpt"] * every:""",
    )
    milestones = {n}
    if short >= 128:
        milestones.update({64, 128, short})

    def snapshot(
        model, opt, streams, carry, cache, record, place, controller, st, provenance, completed, log
    ):
        log.flush()
        ck = dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            streams=streams.state(),
            carry=carry,
            cache=cache,
            record=record,
            place=place,
            state=st.copy(),
            cfg=cfg,
            world_seed=seed + 171103,
            provenance=provenance,
            fixation_controller=controller.state(),
            rng=dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()),
            experiment=(seed, arm, short, long),
        )
        if learner:
            ck.update(motion=learner.net.state_dict(), motion_opt=learner.opt.state_dict())
        if completed in (128, n):
            T.atomic_checkpoint(model.state_dict(), root / f"world_{completed}.pt")
            if learner:
                T.atomic_checkpoint(learner.net.state_dict(), root / f"prior_{completed}.pt")
        T.atomic_checkpoint(ck, root / "latest.pt")
        print("saved", arm, seed, completed, flush=True)

    env = dict(vars(T), learner=learner, milestones=milestones, begin_update=start, snapshot=snapshot)
    exec(compile(source, "<AP1 continuation>", "exec"), env)
    if (root / "log.jsonl").exists():
        rows = [
            l
            for l in (root / "log.jsonl").read_text().splitlines()
            if json.loads(l)["update"] <= start + offset
        ]
        (root / "log.jsonl").write_text("".join(l + "\n" for l in rows))
    hooks = nullcontext()
    if arm == "spatial":
        from .spatial import installed

        hooks = installed()
    tic = time.monotonic()
    with hooks, patch.object(M, "shortcut_loss", captured):
        world = env["p1"](cfg, seed + 171103, root, updates=start + n, checkpoints=False, log_every=1)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - tic
    rows = [json.loads(l) for l in (root / "log.jsonl").read_text().splitlines()]
    assert len(rows) == n and sum(r["steps"] == 64 for r in rows) == short
    assert all(np.isfinite(r["g1"]) and np.isfinite(r["grad_norm"]) for r in rows)
    initial = load(origin(seed) / "world.pt")
    diff = {
        k: float((v.detach().cpu() - initial[k]).norm())
        for k, v in world.named_parameters()
        if k
        in (
            "denoiser.blocks.3.attn.qkv.weight",
            "denoiser.blocks.7.attn.qkv.weight",
            "denoiser.out.0.weight",
            "denoiser.place.stores.0.W1.weight",
            "perception.p_out.weight",
        )
    }
    assert min(diff.values()) > 0
    dump(
        root / "done.json",
        dict(
            seed=seed,
            arm=arm,
            updates=n,
            short=short,
            long=long,
            frames=(short + 4 * long) * 1024,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            seconds_since_resume=elapsed,
            resumed=offset,
            initial_sha=T.file_sha256(origin(seed) / "world.pt"),
            delta_norms=diff,
        ),
    )
    print("done", root.name, elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("arm", choices=["plain", "native", "spatial"])
    parser.add_argument("--short", type=int, default=256)
    parser.add_argument("--long", type=int, default=24)
    parser.add_argument("--tag")
    fit(**vars(parser.parse_args()))
