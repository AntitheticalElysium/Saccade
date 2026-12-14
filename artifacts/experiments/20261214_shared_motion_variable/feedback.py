"""Secondary diagnosis. Hold true movement and native gaze/outcomes fixed. Replace inputs to the next motion prediction only."""

import sys, json, time
import numpy as np
import torch
from saccade import data as D, train as T
from .core import OUT, World, old, live, B
from .reproduce import configure


@torch.no_grad()
def run(seed):
    torch.set_num_threads(1)
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1.45 * 2**30 / total)
    if seed == 73034:
        configure(4, 2, 1, 1)
    ws = {
        "native": World(seed, "native"),
        "spatial": World(seed, "spatial"),
        "learned": World(seed, "native", "anchor"),
        "rope": World(seed, "spatial", "anchor"),
    }
    panel = "ordinary"
    original = dict(np.load(B.OUT / f"dream_{seed}_ordinary.npz"))
    spec = json.load(open(B.BANK / "panels.json"))["panels"][panel]
    items = sorted(spec["items"][:32], key=lambda e: e["length"])
    eps = {e.key: e for e in D.load_split(T.load_cfg())["dev"]}
    saved = {}
    start = time.monotonic()
    for left in range(0, len(items), 4):
        games = [eps[r["key"]] for r in items[left : left + 4]]
        warm = 128
        c = live.gather(ws["native"], games, [0] * 4, warm + 32, old.seedof(panel, left, "fix"))
        base = {k: ws[k].prefix(c, warm, old.seedof(panel, left, "warm")) for k in ("native", "spatial")}
        states = dict(**base, learned=base["native"].fork(), rope=base["spatial"].fork())
        real = {}
        for parent in ("native", "spatial"):
            w = ws[parent]
            with T.autocast(w.device, w.cfg):
                real[parent] = tuple(
                    xx.float() for xx in w.m.perception.periphery(c["frames"][:, warm - 1 : -1])
                )
        for h in range(32):
            t = warm + h
            cmd = c["prev_action"][:, t : t + 1]
            actual = c["position"][:, t : t + 1] - c["position"][:, t - 1 : t]
            for parent, learned in [("native", "learned"), ("spatial", "rope")]:
                w = ws[parent]
                cam = old.Cue(w.den, "identity")
                previous = states[parent]
                other = states[learned]
                p0 = previous.p[:, 0].float()
                p1 = other.p[:, 0].float()
                v0 = previous.v[:, 0].float()
                v1 = other.v[:, 0].float()
                x, v = (r[:, h] for r in real[parent])
                # Disjoint feature groups. Camera support is determined between the preceding two frames.
                last = (c["position"][:, t - 1] - c["position"][:, t - 2]).tolist()
                ok = torch.stack([cam.relation(a)[1] for a in last])
                world = w.den.place.location.world.to(ok.device).expand_as(ok)
                change = lambda mask: torch.where(mask[..., None], p1, p0)
                cases = {
                    "real": (x, v),
                    "parent": (p0, v0),
                    "learnt": (p1, v1),
                    "light": (p0, v1),
                    "appearance": (p1, v0),
                    "map": (change(world), v0),
                    "other": (change(~world), v0),
                    "overlap": (change(ok), v0),
                    "entering": (change(world & ~ok), v0),
                }
                uniform = torch.rand(
                    4,
                    generator=torch.Generator(device="cuda").manual_seed(
                        old.seedof(panel, left, 0, h, "motion")
                    ),
                    device="cuda",
                    dtype=torch.float64,
                )
                targets = actual[:, 0]
                inputs = torch.cat([q[0] for q in cases.values()])
                lights = torch.cat([q[1] for q in cases.values()])
                action = cmd[:, 0].repeat(len(cases))
                pred, lp = live.draw(
                    w.motion, inputs, lights, action, uniform.repeat(len(cases)), return_logp=True
                )
                aim = (targets[:, None] == w.motion.protos).all(-1)
                probs = lp.exp().reshape(len(cases), 4, -1)
                correct = probs[:, aim]
                hold = probs[:, :, (w.motion.protos == 0).all(-1)].squeeze(-1)
                hits = (pred.view(len(cases), 4, 2) == targets).all(-1)
                assert h or torch.equal(p0, p1)

                def add(k, z):
                    saved.setdefault(k, []).append(z.cpu().numpy() if torch.is_tensor(z) else z)

                for k, z in dict(
                    ep=[e.key for e in games],
                    origin=[parent] * 4,
                    h=[h + 1] * 4,
                    action=cmd[:, 0],
                    actual=targets,
                ).items():
                    add(k, z)
                for i, name in enumerate(cases):
                    add(name, correct[i])
                    add(name + "_hit", hits[i])
                    add(name + "_stay", hold[i])
            signals = None
            for name, w in ws.items():
                p, _, _, out, _ = w.generate(
                    states[name],
                    c,
                    t,
                    actual,
                    old.seedof(panel, left, 0, h, "dream"),
                    fixed=signals,
                    diagnostics=False,
                )
                if signals is None:
                    signals = out
                    saved.setdefault("native_gaze", []).append(out[0][:, 0].cpu().numpy())
        print(seed, "feedback", left + 4, round(time.monotonic() - start), flush=True)
    z = {k: np.concatenate(v) for k, v in saved.items()}
    ref = original["fix"][original["policy"] == "record"]
    print("gaze parity", float((z["native_gaze"] == ref).all(1).mean()), flush=True)
    np.savez_compressed(OUT / f"feedback_{seed}.npz", **z)


if __name__ == "__main__":
    run(int(sys.argv[1]))
