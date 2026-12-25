"""Hold the gaze, archive, recent picture and commands fixed. Remove only the earlier bonus from Mamba."""

from .core import np, torch, save, write, load, log, se, mod, time, cat, sys, exists, guard, world
from .forks import CUTS
from .scenario import read, sweep
from . import replay


@torch.no_grad()
def restrict():
    d, x = read()
    j = np.arange(len(x["ep"]))
    alt = (x["key"] ^ 2) * 3 + x["cut"]
    ix = x["paired"]
    e = x["ep"]
    y = x["y"]
    correct = y.argmax(1)
    mask = (np.ptp(y, axis=1) > 0.2) & x["same"]
    inside = (
        mask
        & mask[ix]
        & mask[alt]
        & mask[ix[alt]]
        & (correct != correct[ix])
        & (correct != correct[alt])
        & (correct[ix] != correct[alt[ix]])
    )
    z = dict(index=torch.arange(len(e)), plans=torch.tensor(x["action"]))
    models = [sweep.rebuild("store:forecast_detach", s, "p", "cpu") for s in sweep.SEEDS]
    options = {}

    def assess(data, tag):
        p = np.stack([sweep.predict(net, data, z)[0].numpy() for net in models])
        options[tag] = p

    assess(d, "true")
    for name, keep in [
        ("wood", [68]),
        ("others", [i for i in range(81) if i != 68]),
        ("body", [63, 64, 65, 66, 67]),
        ("nonhud", np.arange(63)),
        ("all", np.arange(81)),
    ]:
        record = d["rec"].clone()
        record[:, keep] = d["rec"][alt][:, keep]
        assess(dict(d, rec=record), name)
    if exists("removed"):
        a = load("removed")
        for i, k in enumerate(("matched_cpu", "removed_cpu")):
            b = a["states"][:, i].reshape(-1, 256)
            assess(dict(d, b=torch.from_numpy(b)), k)
    table = {}
    for name, v in options.items():

        def ret(name):
            return y[j, options[name].argmax(-1)].mean(0)

        table[name] = {}
        for h, t in enumerate(CUTS):
            m = inside & (x["cut"] == h)
            table[name][t] = se(e, ret("true"), m, ret(name))
            if name == "removed_cpu":
                table["reward_" + str(t)] = se(e, ret("matched_cpu"), m, ret(name))
        log(name, [round(v["difference"], 4) for v in table[name].values()])
    save("localized", **options, ok=inside)
    write("localized", table)


@torch.no_grad()
def erase():
    mod("artifacts.experiments.20261216_ap1_integration.common")
    m, cfg, _ = world("cpu")
    replay.DEV = "cpu"
    out = []
    tic = time.monotonic()
    for lo in range(0, 256, 4):
        name = "erase%04d" % lo
        if exists(name):
            out.append(load(name))
            continue
        guard()
        v = load(f"game_{lo:04}")
        d = replay.tape(v)
        # Use identical crops and action history in each edit.
        b = m.belief
        n = d["frames"].size(0)
        carry = b.initial(2 * n, "cpu")
        acc = m.record.zero(n, "cpu")
        states = []
        for left in range(0, d["frames"].shape[1], 32):
            sl = slice(left, left + 32)
            p = m.perception(d["frames"][:, sl], d["fixation"][:, sl])
            ri, rs = m.record.scan(p.p, d["action"][:, sl].bool() & False, acc)
            acc = rs[:, -1].clone()
            emb = b.percept_embed(p, rs).repeat_interleave(2, 0)
            r, stop, cmd = [d[k][:, sl].repeat_interleave(2, 0) for k in ("reward", "terminated", "action")]
            if left == 0:
                assert (r[:, 2] == 1).all()
                r[1::2, 2] = 0
            y, carry = b(b.tokens(emb, r, stop, cmd), carry)
            for t in CUTS:
                if left <= t < left + 32:
                    states.append(y[:, (t - left) * 2].reshape(n, 2, 256).numpy())
        data = np.stack(states, 2)
        save(name, states=data)
        out.append(dict(states=data))
        if lo % 32 == 0:
            log(lo, round(time.monotonic() - tic, 1))
    save("removed", **cat(out))


if __name__ == "__main__":
    if "--erase" in sys.argv:
        erase()
    else:
        restrict()
