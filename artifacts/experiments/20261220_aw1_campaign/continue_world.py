"""Canonical world losses plus one-way policy trainees. No training writes to the AP1 folder."""

from net import (
    torch,
    nn,
    DEV,
    M,
    P,
    CK,
    ROOT,
    RUN,
    gen,
    tensor,
    np,
    time,
    grad,
    guard,
    cast,
    setup,
    world,
    Motor,
    count,
    labels,
    targets,
    save,
)
from views import Tap, targets_at
from saccade import train as T, data as D, predictive_eye as PE
import json, sys, math, copy, gc


def tagged(streams, sz):
    gather = D.gather

    def add(episodes, recs, *args, **kw):
        d = gather(episodes, recs, *args, **kw)
        idx = np.array([[0 if r is None else r[0] for r in line] for line in recs])
        d["source"] = idx
        d["length"] = np.array([[episodes[e].T for e in line] for line in idx])
        return d

    D.gather = add
    try:
        return streams.next(sz)
    finally:
        D.gather = gather


def move(x):
    if isinstance(x, torch.Tensor):
        return x.to(DEV)
    if isinstance(x, dict):
        return {k: move(v) for k, v in x.items()}
    if isinstance(x, list):
        return [move(v) for v in x]
    if isinstance(x, tuple):
        return type(x)(move(v) for v in x)
    if hasattr(x, "__dataclass_fields__"):
        return type(x)(*(move(getattr(x, f)) for f in x.__dataclass_fields__))
    return x


def reference_eye(m, cfg, ck, folder):
    folder.mkdir(exist_ok=True, parents=True)
    # The original trace is immutable. Only newly emitted observations belong in the new experiment.
    ctrl = PE.Controller(m, cfg, folder, DEV, 1)
    state = dict(ck["fixation_controller"])
    if "tag" not in ck:
        state.update(trace_rows=0, log_bytes=0)
    ctrl.load_state(state)
    return ctrl


class Continuation:
    def __init__(self, tag, kinds, seed=1771, base=None, heads=None):
        self.tag = tag
        self.seed = seed
        m, ck = world()
        self.m = m.train()
        self.cfg = cfg = m.cfg
        self.folder = RUN / tag
        self.folder.mkdir(exist_ok=True, parents=True)
        self.bs = cfg["data"]["streams"]
        self.P = cfg["data"]["context_prefix"]
        self.split = D.load_split(cfg)
        eps = self.split["train"]
        self.ann = labels("train", eps)
        m.denoiser.checkpoint = True
        o = cfg["optimizer"]
        self.opt = torch.optim.AdamW(m.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
        self.streams = D.Streams(
            eps, self.bs, self.P, seed=1, targets_offsets=D.frame_offsets(eps), sensor=cfg["memory"]["sensor"]
        )
        self.kinds = kinds
        self.bodies = {}
        self.policy_opt = {}
        for kind in kinds:
            torch.manual_seed(seed)
            model = Motor(kind).cuda()
            self.bodies[kind] = model
            self.policy_opt[kind] = torch.optim.AdamW(
                model.parameters(), lr=1.5e-4, weight_decay=0.01, fused=True
            )
        self.replay = self.folder / "latest.pt"
        src = self.replay if self.replay.exists() else base
        state = torch.load(src, weights_only=False, map_location="cpu", mmap=True) if src else ck
        if src:
            m.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.streams.load_state(state["streams"])
        self.record = move(state["record"])
        self.place = move(state["place"])
        self.cache = move(state["cache"])
        self.carry = move(state["carry"])
        self.frames = state["state"]["frames"]
        self.start = state["state"]["update"]
        self.step = 0
        self.history = []
        if src:
            for name in kinds:
                k = (heads or {}).get(name, name)
                model = self.bodies[name]
                model.load_state_dict(state["motor"][k])
                self.policy_opt[name].load_state_dict(state["policy_opt"][k])
            if src == self.replay:
                assert state["tag"] == tag and state["kinds"] == kinds
                self.step = state["step"]
                self.start -= self.step
                self.history = state["history"]
        self.ctrl = reference_eye(m, cfg, state, self.folder) if base is None else None
        self.base_eye = state["fixation_controller"]
        self.restore = state.get("custom") if src == self.replay else None
        self.eye = None
        print(
            "loaded",
            tag,
            self.start,
            self.step,
            self.frames,
            self.bs,
            self.P,
            {k: count(v) for k, v in self.bodies.items()},
            flush=True,
        )

    def snapshot(self):
        t = self.step
        return dict(
            tag=self.tag,
            kinds=self.kinds,
            step=t,
            history=self.history,
            state=dict(update=self.start + t, frames=self.frames),
            streams=self.streams.state(),
            model=self.m.state_dict(),
            opt=self.opt.state_dict(),
            record=self.record,
            place=self.place,
            cache=self.cache,
            carry=self.carry,
            motor={k: v.state_dict() for k, v in self.bodies.items()},
            policy_opt={k: v.state_dict() for k, v in self.policy_opt.items()},
            fixation_controller=self.ctrl.state() if self.ctrl is not None else self.base_eye,
            custom=self.eye.state() if self.eye else None,
        )

    def checkpoint(self):
        T.atomic_checkpoint(self.snapshot(), self.replay)
        save(
            self.tag,
            dict(tag=self.tag, start=self.start, step=self.step, frames=self.frames, steps=self.history),
        )

    def run_update(self, sz, total, micro, diag=False):
        tick = time.monotonic()
        m = self.m
        k = self.step
        u = self.start + k
        torch.manual_seed(922100 + u)
        chunk = tagged(self.streams, sz)
        y, mask = targets(chunk, self.ann, self.P)
        denom = mask.sum((0, 1))
        period = max(1, min(30, total // 8))
        factor = min(1.0, (k + 1) / period) * (
            0.55 + 0.45 * math.cos(math.pi * max(k - period, 0) / max(1, total - period))
        )
        rate = 1.5e-4 * factor if self.ctrl else 3e-5
        for g in self.opt.param_groups:
            g["lr"] = 1e-5 * g["lr_scale"]
        self.opt.zero_grad(set_to_none=True)
        for opt in self.policy_opt.values():
            opt.zero_grad(set_to_none=True)
            for g in opt.param_groups:
                g["lr"] = rate
        if self.ctrl:
            self.ctrl.prepare(chunk, self.streams, self.carry, self.cache, self.record, self.frames, u)
        else:
            self.eye.prepare(self, chunk, u)
        torch.cuda.synchronize()
        t1 = time.monotonic()
        boot = T.bootstrap_rows(self.cfg, 1, u)
        fw = (
            np.random.default_rng([self.cfg["heads"]["forecast"]["seed"], 1, u]).integers(49, size=(self.bs, sz))
            if self.cfg["heads"].get("forecast")
            else None
        )
        rows_all = np.array_split(np.arange(self.bs), micro)
        logs = []
        sums = {a: [] for a in self.kinds}
        for rows in rows_all:
            c = D.select(chunk, rows)
            pri = self.cache[rows]
            capture = self.ctrl.capture(rows) if self.ctrl else self.eye.capture(rows)
            active = Tap(m)
            with active:
                out = T.p1_losses(
                    m,
                    c,
                    M.carry_rows(self.carry, rows),
                    pri,
                    None,
                    self.cfg,
                    boot[rows],
                    u,
                    None if fw is None else fw[rows],
                    self.record[rows],
                    None,
                    {a: b[rows] for a, b in self.place.items()},
                    gaze_credit=capture,
                )
            terms, new, cached, rec, place = out
            ((m.harmoniser(T.groups(terms)) + terms["noise"]) / micro).backward()
            M.carry_put(self.carry, rows, new)
            self.cache[rows] = cached
            self.record[rows] = rec
            M.place_put(self.place, rows, place)
            logs.append(torch.stack([terms[z].detach() for z in ["g1", "reward", "cont", "tsp"]]))
            del terms, new, cached, rec, place, out
            if self.bodies:
                tab = active.packet(c, pri, self.P)
                res = targets_at(tab, self.bodies, y[rows], mask[rows], denom, True)
                for name, v in res.items():
                    sums[name].append(v)
                del tab, res
            del active
        torch.cuda.synchronize()
        t2 = time.monotonic()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True))
        report = {}
        for name, items in sums.items():
            net = self.bodies[name]
            vals = torch.stack(items).sum(0).view(2, 8) / denom.clamp_min(1)
            report[name] = dict(
                loss=vals[0].tolist(),
                acc=vals[1].tolist(),
                grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)),
            )
            if diag:
                report[name]["layers"] = [grad(q) for q in net.stream.layers]
        obs = int(chunk["valid"][:, self.P :].sum())
        if self.ctrl:
            self.ctrl.learn(obs)
            extra = {}
        else:
            extra = self.eye.learn(self, chunk)
        for opt in self.policy_opt.values():
            opt.step()
        self.opt.step()
        self.step += 1
        self.frames += obs
        sums0 = torch.stack(logs).mean(0).tolist()
        torch.cuda.synchronize()
        log = dict(
            k=self.step,
            frames=self.frames,
            seconds=time.monotonic() - tick,
            look=t1 - tick,
            main=t2 - t1,
            peak=torch.cuda.max_memory_allocated() / 2**30,
            g1=sums0[0],
            reward=sums0[1],
            cont=sums0[2],
            tsp=sums0[3],
            world_grad=gn,
            lr=rate,
            n=denom.tolist(),
            **report,
            **extra,
        )
        if diag:
            log["fix"] = chunk["fixation"][:, self.P :].tolist()
        self.history.append(log)
        return log


def line(l):
    print(
        "step",
        l["k"],
        "time",
        round(l["seconds"], 3),
        "look",
        round(l["look"], 3),
        "peak",
        round(l["peak"], 3),
        "g1",
        round(l["g1"], 6),
        {k: round(v["loss"][0], 4) for k, v in l.items() if isinstance(v, dict) and "loss" in v},
        flush=True,
    )


def run(agent, n, sz, micro, every=25):
    guard()
    for j in range(agent.step, n):
        if j % 20 == 0:
            guard()
        note = agent.run_update(sz, n, micro)
        if j % 10 == 9 or j < 3:
            line(note)
        if agent.step % every == 0 or agent.step == n:
            agent.checkpoint()
    print("finished", agent.tag, agent.step, flush=True)


def main():
    setup()
    tag, n, sz, micro = sys.argv[1:5]
    agent = Continuation(tag, ["post", "prior", "revise"])
    run(agent, int(n), int(sz), int(micro), 1 if tag.startswith("test") else 25)


if __name__ == "__main__":
    main()
