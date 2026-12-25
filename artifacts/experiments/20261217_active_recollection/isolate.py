"""Separate the old encounter, old endowment and first scalar reward. Paired tests only."""

from .core import np, torch, world, RUN, sys, cat, load, save, write, log
from . import events, replay, learn, episodes


@torch.no_grad()
def acquire():
    from importlib import import_module

    import_module("artifacts.experiments.20261216_ap1_integration.common")
    m, _, _ = world("cpu")
    replay.DEV = events.DEV = "cpu"
    out = []
    for j in range(512, 896, 4):
        source = load(f"education_{j:04d}")
        d = {k: x[:, :2].clone() for k, x in replay.tape(source).items()}
        d["first"] = torch.zeros_like(d["action"], dtype=torch.bool)
        d["first"][:, 0] = True
        data = {}
        rev = torch.arange(16) ^ 2
        f = d["frames"]
        assert f.shape[-3:] == (63, 63, 3)
        for tag in ["cpu", "all", "field", "counters", "before", "after", "without"]:
            x = f.clone()
            if tag == "all":
                x = f[rev]
            if tag == "field":
                x[:, :, :49] = f[rev, :, :49]
            if tag == "counters":
                x[:, :, 49:] = f[rev, :, 49:]
            if tag == "before":
                x[:, 0] = f[rev, 0]
            if tag == "after":
                x[:, 1] = f[rev, 1]
            pay = d["reward"].clone()
            if tag == "without":
                pay[:, 1] = 0
            e = events.encode(m, {**d, "frames": x, "reward": pay})[0]
            data[tag] = e["x"][:, 0]
        data["native"] = load(f"events_{j:04d}")["x"][:, 0]
        np.testing.assert_array_equal(data["all"], data["cpu"][rev])
        out.append(data)
    v = cat(out)
    log("rms", np.sqrt(((v["native"].astype(float) - v["cpu"]) ** 2).mean()))
    save("first_event", **v)


@torch.no_grad()
def evaluate():
    x = load("first_event")
    a, b = learn.pull()
    u = np.flatnonzero(a["e"] >= 512)
    d = {k: v[u].copy() for k, v in a.items()}
    for k in ("flip", "opposite"):
        d[k] -= u[0]
    h = d["b"].min()
    d["b"] -= h
    bank = {k: torch.as_tensor(v[h:]) for k, v in b.items()}
    np.testing.assert_array_equal(bank["x"][:, 0].numpy(), x["native"])
    raw = {k: torch.tensor(v) for k, v in d.items()}
    results = {}
    for s in episodes.SEEDS:
        tab = {**raw, **{k: torch.tensor(v[u]) for k, v in load(f"teaching_{s}").items()}}
        for mode in ["recall", "self"]:
            net = episodes.Query(mode)
            net.load_state_dict(
                torch.load(RUN / f"adjusted_{mode}_{s}.pt", map_location="cpu", weights_only=True)["state"]
            )
            for tag in list(x) + ["distractor"] if mode == "recall" else ["self"]:
                ev = {k: v.clone() for k, v in bank.items()}
                if tag in x:
                    ev["x"][:, 0] = torch.tensor(x[tag])
                if tag == "without":
                    ev["r"][:, 0] = 0.0
                if tag == "distractor":
                    ev["x"][:, 9] = bank["x"][torch.arange(len(x["native"])) ^ 2, 9]
                out = episodes.test(net, (tab, ev))[0].numpy()
                if tag == "native":
                    np.testing.assert_allclose(
                        out, load(f"adjusted_recall_{s}")["full"][u], atol=0.0001, rtol=0.0002
                    )
                results.setdefault(tag, []).append(out)
    v = {k: np.stack(w) for k, w in results.items()}
    save("isolate", **v)
    out = {}
    for role, mask in [("calibration", d["e"] < 640), ("transfer", d["e"] >= 640)]:
        out[role] = {}
        for step in [26, 62]:
            z = learn.summarize({**d, "ok": d["ok"] & mask}, v, step)
            out[role][step] = z
            log(role, step, [(k, round(f["correct"]["mean"], 3)) for k, f in z.items()])
    write("isolate", out)


if __name__ == "__main__":
    if "--test" not in sys.argv:
        acquire()
    if "--acquire" not in sys.argv:
        evaluate()
