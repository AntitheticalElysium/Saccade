"""Location mechanism transplants on the same held-out offers with all other computations shared."""

from .core import torch, np, save, restore, read, write, log, RUN, measure, sys
from .sweep import rebuild, SEEDS, predict
from .dataset import dataset, branch
from .grades import metrics


def compute():
    d = dataset("dev")
    winner = read("selection_old")["winner"]
    assert winner == "store:forecast_detach"
    for tag in ["7", "5", "old"]:
        z = branch("dev", tag)
        eligible = z["rows"][:, 2] == 0
        z = {k: v[eligible] for k, v in z.items()}
        for s in SEEDS:
            dest = f"mechanism_{tag}_{s}"
            if (RUN / (dest + ".npz")).exists():
                continue
            out = {}
            for arm, modes in [
                (winner, ["forecast_detach", "map", "meanphase", "unit", "fixed", "none"]),
                ("store", ["forecast", "fixed"]),
            ]:
                net = rebuild(arm, s, "old", "cpu")
                net.freq_for_intervention = torch.tensor(restore("camera")["freq"], dtype=torch.float32)
                for mode in modes:
                    net.mode = mode
                    x, y, p = predict(net, d, z, bs=192)
                    key = ("trained_" if arm == winner else "control_") + mode
                    out[key] = x.numpy()
                    if mode in ("forecast_detach", "fixed", "map"):
                        out["p_" + key] = p.softmax(-1).numpy()
            save(dest, **out)
            log(dest)


def score():
    out = {}
    for tag in ["old", "5", "7"]:
        z = {k: v.numpy() for k, v in branch("dev", tag).items()}
        use = z["rows"][:, 2] == 0
        z = {k: v[use] for k, v in z.items()}
        ep = z["rows"][:, 0]
        arms = [restore(f"mechanism_{tag}_{s}") for s in SEEDS]
        a = {k: np.stack([p[k] for p in arms]) for k in arms[0]}
        stored = restore(f"pred_old_{tag}_store:forecast_detach")["full"][:, use]
        ref = a["trained_forecast_detach"]
        np.testing.assert_allclose(stored, ref, atol=0.001, rtol=0.001)
        win = metrics(ref, z)
        prior = restore("camera")["steps"]
        i = np.where(~prior.any(1))[0].item()
        active = z["live"][:, :, :-1].mean(-1) > 0.9
        clear = z["step"][:, :, :-1, i].max(-1) < 0.2
        blocked = z["step"][:, :, :-1, i].max(-1) > 0.8
        risk = active & blocked
        trials = {}
        for k, v in a.items():
            if k.startswith("p_"):
                continue
            row = metrics(v, z)
            trial = dict(
                gain=measure(ep, win["value"].mean(0), y=row["value"].mean(0)),
                switch=measure(ep, (ref.argmax(-1) != v.argmax(-1)).mean(0)),
            )
            for key, m in [("clear", active & clear), ("blocked", risk)]:
                trial[key] = measure(ep, abs(ref - z["total"]).mean(0), m, abs(v - z["total"]).mean(0))
            if "p_" + k in a:
                q = a["p_" + k][:, :, :, :-1]
                truth = z["step"][:, :, :-1]
                alive = z["live"][:, :, :-1]
                match = np.take_along_axis(truth[None], q.argmax(-1)[..., None], axis=-1)[..., 0].mean(0)
                r = np.where(alive > 0, match / alive.clip(0.01), 0)
                trial["at_first"] = measure(ep, r[:, :, 0])
                trial["at_last"] = measure(ep, r[:, :, -1], alive[:, :, -1] > 0.95)
            trials[k] = trial
            log(tag, k, round(trial["gain"]["reference"], 5), np.round(trial["gain"]["ci95"], 5))
        out[tag] = dict(
            trials=trials,
            parity=abs(ref - stored).max(),
            choice_diff=int((ref.argmax(-1) != stored.argmax(-1)).sum()),
        )
    write("motion", out)


if __name__ == "__main__":
    if "--score" not in sys.argv:
        compute()
    score()
