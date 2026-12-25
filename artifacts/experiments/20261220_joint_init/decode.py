"""Counter probes are disposable. The same TRAIN/DEV split, labels, nonlinear fits and clocks as the earlier payload audit."""

import numpy as np, torch, sys, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
P = ROOT.parent
sys.path[:0] = [str(P / "20261219_belief_audit"), str(P / "20261219_phase4")]
import payload as old
from grade import estimates


def score():
    torch.set_num_threads(2)
    d = []
    hold = []
    regular = []
    for g in [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12]:
        z = dict(np.load(RUN / f"obs{g}.npz"))
        n = len(z["truth"])
        for key in ["initial", "response", "forecast"]:
            z[key] = z[key].astype("f").reshape(-1, 1296)
        for label, sel in [("observed", slice(None, n)), ("ordinary", slice(n, None))]:
            loss = (z["response"][sel] - z["forecast"][sel]) ** 2
            lag = (z["response"][sel] - z["initial"][sel]) ** 2
            regular.append(
                dict(
                    g=g,
                    n=len(loss),
                    panel=label,
                    err=float(loss.mean()),
                    copy=float(lag.mean()),
                    rms=float(z["rms"]),
                    maxrec=float(z["maxrec"]),
                )
            )
        hold.extend([g >= 9] * n)
        d.append({k: v[:n] for k, v in z.items() if v.ndim > 0})
    z = {k: np.concatenate([item[k] for item in d]) for k in d[0]}
    held = np.array(hold)
    prev = np.load(P / "20261219_belief_audit/payload.npz")
    for key, k in [("tag", "tag"), ("truth", "truth"), ("w", "world"), ("src", "time")]:
        assert np.array_equal(prev[key], z[k][held])
    typ = z["tag"] == "drink"
    truth = z["truth"]
    a = z["prior"].astype("f")
    b = z["post"].astype("f")
    o = z["orig"].astype("f")
    p = z["initial"]
    t = z["response"]
    err = t - z["forecast"]

    def comp(x, seed=1826, width=256):
        r = torch.randn(width, x.shape[1], generator=torch.Generator().manual_seed(seed))
        return (torch.tensor(x) @ r.T / x.shape[1] ** 0.5).bfloat16().float().numpy()

    def cat(*args):
        return np.concatenate(args, 1)

    tests = {
        "stored_pre": z["recorded"].astype("f"),
        "prior": a,
        "posterior": b,
        "before": o,
        "post_minus_prior": b - a,
        "state_change": b - o,
        "pre_post": cat(a, b),
        "post_pair": cat(o, b),
        "raw_change": comp(t - p),
        "forecast_error": comp(err),
        "error_abs": comp(abs(err)),
        "forecast": comp(z["forecast"]),
        "posterior_error": cat(b, comp(err)),
        "post_history_error": cat(o, b, comp(err)),
        "posterior_change": cat(b, comp(t - p)),
        "pre_post_error": cat(a, b, comp(err)),
        "post_pair_change": cat(o, b, comp(t - p)),
        "halfstate_halferror": cat(comp(b, 1232, 128), comp(err, 1826, 128)),
    }

    def decode(x):
        y = np.empty((held.sum(), 3, 2), int)
        for water in [True, False]:
            tr = (typ == water) & ~held
            h = (typ == water) & held
            y[typ[held] == water] = old.classify(x[tr], x[h], truth[tr])
        return y

    preds = {}
    for k, v in tests.items():
        path = RUN / f"probe_{k}.npy"
        if not path.exists():
            np.save(path, decode(v))
        preds[k] = np.load(path)
        print(k, ((preds[k][:, :, 1] - preds[k][:, :, 0]) == np.diff(truth[held], axis=1)).mean(0), flush=True)
    np.savez_compressed(ROOT / "probes.npz", **preds, **{k: prev[k] for k in ("w", "truth", "tag", "src")})
    c = np.load(P / "20261219_belief_audit/counters.npz")
    order = np.argsort(prev["w"], kind="stable")
    assert np.array_equal(c["world"], prev["w"][order]) and np.array_equal(c["source"], prev["src"][order])
    distinct = np.unique(np.c_[c["world"], c["source"]], axis=0, return_index=True)[1]
    out = {}
    for name, mask in [
        ("all", np.ones(len(order), bool)),
        ("distinct", distinct),
        ("conflict", c["native"] != c["after"]),
        ("standard", c["native"] == c["after"]),
    ]:
        data = {}
        for k, v in preds.items():
            data[k] = (np.diff(v[:, 1:], axis=2)[:, :, 0] == np.diff(truth[held], axis=1)).mean(1)[order][mask]
            data[k + "_absolute"] = (v[:, 1:] == truth[held, None]).all(2).mean(1)[order][mask]
        for k, ref in [
            ("post_pair_change", "post_pair"),
            ("post_history_error", "post_pair"),
            ("pre_post_error", "pre_post"),
            ("posterior_error", "posterior"),
            ("posterior_change", "posterior"),
            ("forecast_error", "raw_change"),
            ("post_minus_prior", "posterior"),
            ("posterior", "prior"),
        ]:
            data[k + "_vs_" + ref] = data[k] - data[ref]
        out[name] = estimates(c["world"][mask], data)
    out["prediction"] = regular
    (ROOT / "belief.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if "--wait" in sys.argv:
        while not (RUN / "obs8.npz").exists():
            time.sleep(8)
        time.sleep(2)
    score()
