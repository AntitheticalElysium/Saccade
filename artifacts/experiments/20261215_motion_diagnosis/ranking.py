"""Change a single conflicting movement or image on the six-action futures. Other trajectories reuse the baseline."""

import sys
import time
from .metrics import load, read, dump, SEEDS, eq, estimate, until
import torch
import numpy as np
from .lib import init, P, OUT, DELTA, live, D, save, old, reward
from .action import observe
from .dream import rekey


@torch.no_grad()
def run(seed):
    w = init(seed)
    correct = P.World(seed, "correction")
    z = load(f"actions_{seed}")
    f = load("facts")
    cases = read("roots")["roots"]
    by = {e.key: e for e in D.load_split(w.cfg)["dev"]}
    wrong = z["native_conf"] & ~eq(DELTA[z["native_tok"]], z["native_move"])
    mask = wrong & until(wrong) & until(z["native_end"])
    columns = ["mean", "end", "nll"]
    result = {arm + "_" + key: z["native_" + key].copy() for key in columns for arm in ["visual", "address"]}
    start = time.monotonic()
    for left in range(0, len(cases), 12):
        sub = slice(left, left + 12)
        rows = cases[sub]
        if not mask[sub, :, :, :3].any():
            continue
        c = live.gather(
            w, [by[r["ep"]] for r in rows], [r["t"] - 39 for r in rows], 44, old.seedof("fork", left, "fix")
        )
        fn = observe(w, c, old.seedof("fork", left, "context"))
        for j in range(6):
            action = torch.as_tensor(f["actions"][sub, j], device="cuda", dtype=torch.long)
            c["prev_action"][:, 40:] = action
            c["action"][:, 39:43] = action
            c["action"][:, 43] = 0
            c["reward"][:, 40:] = torch.as_tensor(f["reward"][sub, j], device="cuda")
            for draw in range(2):
                if not mask[sub, j, draw, :3].any():
                    continue
                base = fn(action[:, :1])
                for h in range(3):
                    if not mask[sub, j, draw, h:3].any():
                        break
                    s = old.seedof("branch", left, draw, h)
                    pre = base.fork()
                    cmd = action[:, h : h + 1]
                    d = w.sampled_step(base, cmd, s + 1000)
                    out = w.generate(base, c, 40 + h, d, s)
                    assert np.array_equal(z["native_move"][sub, j, draw, h], d[:, 0].cpu().numpy())
                    assert np.array_equal(z["native_nll"][sub, j, draw, h], out[4].cpu().numpy())
                    keep = mask[sub, j, draw, h]
                    if not keep.any():
                        continue
                    seen = torch.as_tensor(DELTA[z["native_tok"][sub, j, draw, h]], device="cuda")
                    for arm in ("address", "visual"):
                        if arm == "address":
                            st = base.fork()
                            rekey(
                                st,
                                torch.where(
                                    torch.as_tensor(keep[:, None, None], device="cuda"),
                                    pre.xy + seen[:, None],
                                    base.xy,
                                ),
                            )
                        else:
                            st = pre.fork()
                            correct.generate(st, c, 40 + h, d, s, fixed=out[3])
                        for k in range(h + 1, 4):
                            key = old.seedof("branch", left, draw, k)
                            step = w.sampled_step(st, action[:, k : k + 1], key + 1000)
                            avg = reward(w, st.belief)
                            v = w.generate(st, c, 40 + k, step, key)
                            for field, val in zip(columns, (avg, v[3][2][:, 0], v[4])):
                                result[arm + "_" + field][sub, j, draw, k][keep] = val.cpu().numpy()[keep]
        print(seed, left + 12, round(time.monotonic() - start, 1), flush=True)
    save(OUT / f"ranking_{seed}.npz", trigger=mask, **result)


def report():
    def collect(kind):
        arrays = [load(f"{kind}_{seed}") for seed in SEEDS]
        return {k: np.concatenate([q[k] for q in arrays]) for k in arrays[0]}

    x = collect("actions")
    r = collect("ranking")
    f = load("facts")
    ep = np.array([z["ep"] for z in read("roots")["roots"]] * 2)
    td = f["reward"] * until(f["end"])
    true = np.tile(td.sum(-1), (2, 1))
    relevant = np.ptp(true, axis=1) > 1e-6
    active = r["trigger"][..., :3].any((1, 2, 3))
    rankings = {}
    report = {}
    for method in ["native", "address", "visual", "correction"]:
        raw = r if method in ("address", "visual") else x
        forecast = (raw[method + "_mean"] * until(raw[method + "_end"])).sum(-1).mean(2)
        win = forecast.argmax(1)
        cost = true.max(1) - true[np.arange(len(ep)), win]
        rankings[method] = cost, win
        report[method] = {}
        for label, mask in [("all", relevant), ("affected", relevant & active)]:
            report[method][label] = dict(
                regret=estimate(ep, cost, mask, b=rankings["native"][0]),
                best=estimate(ep, cost < 1.0e-6, mask),
                changed=estimate(ep, win != rankings["native"][1], mask),
            )
        if method in ("address", "visual"):
            assert np.array_equal(rankings["native"][1][~active], win[~active])
            post = np.cumsum(r["trigger"], axis=-1) - r["trigger"].astype(int) > 0
            report[method]["later_nll"] = estimate(ep, raw[method + "_nll"], post, b=x["native_nll"])
        print(method, report[method]["all"]["regret"], report[method]["affected"]["changed"])
    dump("ranking", report)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        report()
    else:
        run(int(sys.argv[1]))
