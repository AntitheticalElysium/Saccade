"""Does selective withdrawal of memory for the four possible moves or the recently returned places affect imitation?
DEV-only, using labels for interventions, never for fitting or serving a motor readout."""

from .common import C, OUT, np, torch, guard, log, save, dump, measure, gather
from .extract import select, compute, T
from .fit import SEEDS, rebuild
from .dataset import read
from .evaluate import probs, kld
import sys


def conditions(maps, ids, j):
    old = torch.as_tensor(np.stack([C.Q.exposure(maps[i], np.arange(T))[2] for i in ids])) > 8
    near = torch.as_tensor((abs(C.Q.OFF).sum(1) == 1)).expand_as(old)

    def remove(supported):
        g = torch.Generator().manual_seed(7842 + j)
        masks = {}
        for key, u in [("move", near), ("return", old)]:
            target = supported & u
            allow = supported & ~u
            n = torch.minimum(target.sum(-1, keepdim=True), allow.sum(-1, keepdim=True))

            def take(x):
                rank = torch.rand(x.shape, generator=g).masked_fill(~x, 2).argsort(-1).argsort(-1)
                return rank < n

            masks[key] = take(target)
            masks[key + "control"] = take(allow)
        return masks, {k + "_mask": x.numpy() for k, x in masks.items()}

    return remove


@torch.no_grad()
def run(smoke):
    guard()
    m, cfg, _ = C.make()
    data, order = select(cfg, "dev")
    dev = read("dev")
    with np.load(C.S.LABELS / "s0_dev_labels.npz") as f:
        maps = C.G.episode_grids({k: f[k] for k in f.files if k.startswith(("s_", "t_", "ep_"))})
    nets = [rebuild("motor", "world", seed) for seed in SEEDS]
    names = ["move", "movecontrol", "return", "returncontrol"]
    for j in range(0, len(order), 2):
        guard()
        fname = f"lesion{j:03d}"
        if (OUT / (fname + ".npz")).exists():
            continue
        sl = torch.arange(j * T, (j + 2) * T)
        if not dev["expert"][sl].any():
            continue
        ids = order[j : j + 2]
        c = gather(data, ids, T)
        test = compute(m, c, 91402 + j, names, ablate=conditions(maps, ids, j))
        gap = np.max(abs(test["world"].reshape(-1, 95, 256).astype(float) - dev["world"][sl].numpy()))
        raw = test["world"].reshape(-1, 95, 256).astype(float)
        discrepancy = raw - dev["world"][sl].numpy()
        rms = np.sqrt((discrepancy**2).mean() / (raw**2).mean())
        diff = np.abs(discrepancy)
        log("repeat", j, gap, rms, (diff > 0).sum(), (diff > 0).mean())
        # Recompute the factual reference inside every paired test. Half precision has ULP=1 at |x|=1024.
        assert rms < 0.00015 and (diff > 0).mean() < 0.05, (gap, rms)
        assert np.array_equal(c["action"][:, :128].flatten().numpy(), dev["target"][sl].numpy())
        for f in ["p", "v", "raw", "b"]:
            y = dev[f][sl].numpy().astype(float)
            x = test[f].reshape(y.shape).astype(float)
            assert np.sqrt(((x - y) ** 2).sum() / (y * y).sum()) < 0.00015
        res = dict(ix=sl.numpy(), maxdiff=gap, rms=rms)
        for name in names + ["world"]:
            inp = {**dev, "change": torch.as_tensor(test[name]).flatten(0, 1)}
            b = {"b": inp["b"][sl].float(), "raw": inp["raw"][sl].float(), "second": inp["change"].float()}
            res[name] = torch.stack([net(b)[:, 0] for net in nets]).numpy()
            if name != "world":
                res[name + "_mask"] = test[name + "_mask"].reshape(len(sl), -1)
        log(j, gap)
        if smoke:
            return
        save(fname, **res)
    report()


def report():
    d = read("dev")
    files = sorted(OUT.glob("lesion???.npz"))
    rows = [dict(np.load(p)) for p in files]
    ix = np.concatenate([x["ix"] for x in rows])
    e = d["episode"][ix].numpy()
    label = d["target"][ix].numpy()
    mask = d["expert"][ix].numpy()
    assert mask.sum() == int(d["expert"].sum())
    vals = {
        k: np.concatenate([x[k] for x in rows], axis=1)
        for k in ["world", "move", "return", "movecontrol", "returncontrol"]
    }
    p = {k: probs(x) for k, x in vals.items()}
    info = {k: kld(v, label).mean(0) for k, v in p.items()}
    tv = {k: np.abs(v - p["world"]).sum(-1).mean(0) / 2 for k, v in p.items()}
    prior = np.stack([np.load(OUT / f"motor_world_{seed}.npz")["pred"][ix, 0] for seed in SEEDS])
    delta = np.max(abs(prior - vals["world"]))
    assert delta < 0.002, delta
    out = dict(
        controls=dict(
            state=float(max(a["maxdiff"] for a in rows)),
            relative_rms=float(max(a["rms"] for a in rows)),
            logit=float(delta),
        )
    )
    for key in ["move", "return"]:
        k2 = key + "control"

        def n(k):
            return np.concatenate([x[k + "_mask"].sum(1) for x in rows])

        assert np.array_equal(n(key), n(k2))
        use = (n(key) > 0) & mask
        out[key] = dict(
            count=measure(e, n(key), use),
            nll=measure(e, info[key], use, info["world"]),
            vs_random=measure(e, info[key], use, info[k2]),
            tv=measure(e, tv[key], use, tv[k2]),
            changed=measure(e, (p[key].argmax(-1) != p["world"].argmax(-1)).mean(0), use),
        )
        log(key, out[key]["tv"], out[key]["nll"])
    dump("specific", out)
    save(
        "specific",
        ep=e,
        label=label,
        expert=mask,
        **{k: x.astype("f") for k, x in p.items()},
        nmove=n("move"),
        nreturn=n("return"),
    )


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        run("--smoke" in sys.argv)
