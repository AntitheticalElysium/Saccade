"""Same random quantiles and commands, substituting real sight immediately before the first departure."""

import json
import numpy as np
import torch
from saccade import data as D, train as T, model as M
from .core import B, OUT, old, live, dump
from .stats import P, ORDER
from .audit import load_files


@torch.no_grad()
def record():
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.125)
    cfg = T.load_cfg()
    split = D.load_split(cfg)
    panels = json.load(open(B.BANK / "panels.json"))["panels"]
    out = {}
    for seed in P.SEEDS:
        for arm in ("native", "spatial"):
            ck = B.folder(seed, arm)
            m = M.Perception(cfg).cuda().eval()
            m.load_state_dict(
                {k[11:]: v for k, v in B.load(ck / "world_280.pt").items() if k.startswith("perception.")}
            )
            net = B.motion_head(seed).cuda().eval()
            net.load_state_dict(B.load(ck / "prior_280.pt"))
            traces = {}
            for name in P.PANELS:
                spec = panels[name]
                items = spec["items"][:32] if name == "ordinary" else spec["items"]
                items = sorted(items, key=lambda x: x["length"])
                eps = {e.key: e for e in split[spec["split"]]}
                for left in range(0, len(items), 4):
                    block = items[left : left + 4]
                    warm = 128 if name == "ordinary" else min(v["length"] for v in block) - 32
                    frames = []
                    actions = []
                    steps = []
                    for r in block:
                        ep = eps[r["key"]]
                        frames.append(D.frames_of(ep, warm - 1, warm + 30))
                        actions.append(D.episode_fields(ep)["actions_taken"][warm - 1 : warm + 31])
                        steps.append(
                            np.diff(
                                D.position(cfg["memory"]["sensor"], ep, np.arange(warm - 1, warm + 32)),
                                axis=0,
                            )
                        )
                    act = torch.stack(actions).cuda()
                    with T.autocast(torch.device("cuda"), cfg):
                        p, v = m.periphery(torch.tensor(np.stack(frames), device="cuda"))
                    sampled = []
                    prob = []
                    for h in range(32):
                        gen = torch.Generator(device="cuda").manual_seed(
                            old.seedof(name, left, 0, h, "motion")
                        )
                        u = torch.rand(4, generator=gen, device="cuda", dtype=torch.float64)
                        pred, lp = live.draw(net, p[:, h], v[:, h], act[:, h], u, return_logp=True)
                        sampled.append(pred.cpu().numpy())
                        target = torch.as_tensor(np.stack(steps)[:, h], device="cuda")
                        prob.append(lp.exp()[(target[:, None, :] == net.protos).all(-1)].cpu().numpy())
                    for j, r in enumerate(block):
                        traces[r["key"]] = dict(
                            act=act[j].tolist(),
                            delta=steps[j].tolist(),
                            sampled=np.stack(sampled, 1)[j].tolist(),
                            p=np.stack(prob, 1)[j].tolist(),
                        )
            out[str(seed) + arm] = traces
    dump(OUT / "real_input_draws.json", out)


def join():
    rows = json.load(open(OUT / "real_input_draws.json"))
    d = P.stack(load_files(True))
    out = {}
    for arm in ORDER:
        st = "spatial" if arm in ("spatial", "rope") else "native"
        indices = P.trajectories(d, (d["driver"] == arm) & (d["policy"] == "sample"))
        assert len(indices) == 128
        recovered = []
        before = []
        overall = []
        when = []
        for idx in indices:
            x = rows[str(d["seed"][idx[0]]) + st][d["episode"][idx[0]]]
            assert np.array_equal(d["actual"][idx], x["delta"]) and np.array_equal(d["action"][idx], x["act"])
            hit = (np.array(x["sampled"]) == x["delta"]).all(-1)
            overall.append(hit)
            err = np.flatnonzero((d["actual"][idx] != d["step"][idx]).any(1))
            if len(err):
                i = int(err[0])
                recovered.append(bool(hit[i]))
                when.append(i + 1)
                before.append(x["p"][i])
        raw = np.stack(overall)
        out[arm] = dict(
            first_misses=len(recovered),
            same_draw_on_real_correct=sum(recovered),
            mean_real_probability=float(np.mean(before)),
            median_time=float(np.median(when)),
            all_steps_on_real=float(raw.mean()),
            real_all15=int(raw[:, :15].all(1).sum()),
            real_all32=int(raw.all(1).sum()),
        )
    print(out)
    dump(OUT / "first_departure.json", out)


if __name__ == "__main__":
    import sys

    if "--join" in sys.argv:
        join()
    else:
        record()
