"""Forecast transfer to the earlier, separate yield-only worlds. Never fit here."""

import inside as I, outcomes as O
from outcomes import R, D, np, sys, torch, json
from scan import predict, Correction
from pathlib import Path
from net import setup, DEV, guard


def stats(table, life, varied, tag):
    rng = np.random.default_rng(322)
    w = rng.multinomial(96, np.full(96, 1 / 96), 10000)
    scores = {}
    rows = {}
    for k, x in table.items():
        if x.ndim == 2:
            x = x[None]
        scores[k] = {}
        for name, m in dict(
            all=np.ones_like(life, bool),
            late=life > 0,
            first=life == 0,
            yields=varied[:, None] * np.ones_like(life, bool),
            standard=(~varied[:, None]) * np.ones_like(life, bool),
        ).items():
            vals = (x * m).sum(2, dtype=float)
            n = m.sum(1)
            means = vals.mean(0)
            ratio = (w @ means) / (w @ n)
            rows[k + "__" + name] = np.c_[means, n]
            scores[k][name] = dict(
                mean=float(means.sum() / n.sum()),
                interval=np.quantile(ratio, [0.0125, 0.9875]).tolist(),
                seeds=(vals.sum(1) / n.sum()).tolist(),
            )
    (R / f"{tag}.json").write_text(json.dumps(scores, indent=1) + "\n")
    np.savez_compressed(R / f"{tag}.npz", **rows)


def hashes(folder, nums):
    return {h for n in nums for h in json.loads((folder / f"batch{n}.json").read_text())["hashes"]}


@torch.no_grad()
def run():
    setup()
    source = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
    a = hashes(D, range(28, 41))
    b = hashes(source, range(9, 13))
    assert not a & b and len(b) == 96 and len(a) == 312
    O.D = I.D = source
    m = O.model("control", DEV)
    variants = []
    for g in range(9, 13):
        guard()
        I.extract(m, g)
        if not (R / "run" / f"state_{g}.npy").exists():
            O.score(m, g, False)
        variants.extend([bool(s) for s in json.loads((source / f"batch{g}.json").read_text())["rules"]])
    varied = np.asarray(variants)
    assert varied.sum() == 48
    dev = I.dataset(m, 9, 13)
    life = dev[1].cpu().numpy() - 1
    l = dev[1] - 1
    Y = dev[-1]
    H = torch.tensor(
        np.concatenate([np.load(R / "run" / f"state_{g}.npy", mmap_mode="r") for g in range(9, 13)]),
        device=DEV,
    )
    ch = Y.unique()
    tables = {}
    for arm in ("none", "all", "life", "pooled", "truncated"):
        for seed in (3231, 3232, 3233):
            net = Correction().to(DEV)
            f = ("scan_" if arm != "none" else "") + arm + "_" + str(seed) + ".pt"
            net.load_state_dict(torch.load(R / "run" / f, weights_only=True, map_location=DEV))
            for mode in ["intact", "cut"] if arm == "all" else ["intact"]:
                readings = []
                for ids in np.split(np.arange(96), 16):
                    x, y = H[ids].float(), Y[ids]
                    r = (
                        predict(net, x, y, l[ids], arm, ch, mode)
                        if arm != "none"
                        else net(x, y, l[ids], "none")
                    )
                    lp = (m.outcome.reward(x) + r).log_softmax(2).gather(2, y[:, :, None]).squeeze(2)
                    readings.append(lp.cpu().numpy())
                tables.setdefault(arm if mode == "intact" else mode, []).append(np.concatenate(readings))
    tables = {k: np.stack(v) for k, v in tables.items()}
    for key in ("none", "life", "pooled", "cut"):
        for name in ["all", "truncated"]:
            if name == "truncated" and key == "cut":
                continue
            tables[name + "-" + key] = tables[name] - tables[key]
    stats(tables, life, varied, "other_worlds")
    out = {}
    for arm in ("none", "pooled", "all"):
        net = Correction().to(DEV)
        net.load_state_dict(torch.load(R / "run" / f"inside_{arm}.pt", map_location=DEV, weights_only=True))
        for mode in ["intact", "cut", "deny", "base"] if arm == "all" else ["intact"]:
            key = arm if mode == "intact" else mode
            out[key], delta = I.epoch(m, net, dev, arm, mode)
            print("transferred", key, out[key].mean((0, 1)), delta, flush=True)
    tbl = {k: v.sum(2) for k, v in out.items()}
    for k in ["none", "pooled", "cut", "deny", "base"]:
        tbl["all-" + k] = tbl["all"] - tbl[k]
    stats(tbl, life, varied, "other_inside")


if __name__ == "__main__":
    run()
