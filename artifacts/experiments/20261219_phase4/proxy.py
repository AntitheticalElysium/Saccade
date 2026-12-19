"""Cache-write fidelity check, independently of training. Match a coherent real prefix and noise across writes."""

from replay import R, S, E, M, T, DEV, torch, np, ROOT, SEED, gpu_check, gen, data
from grade import estimates
import json, sys, time


@torch.no_grad()
def batch(m, h, x, t, seed):
    f = R.memory(x, t)
    ctx = R.context(m, x, f.t, True, seed + 100)
    n = len(t)
    d = 2
    noise = R.random_noise(n * d, seed)
    ct = S.multiply(ctx, d)
    slots = S.expand(f, d)
    g = torch.randn((n * d, 1, 9, 64), generator=gen(seed + 32), device=DEV)
    p, v = x.p[slots.t, None].float(), x.v[slots.t, None].float()
    lag = x.p[slots.t - 1].float()
    with T.autocast(DEV, m.cfg):
        h.inputs(slots)
        p4, v4 = R.predict(m, ct, slots, h, noise, steps=4)
        ctr = m.belief.memory(ct["bp"]), ct["record"]
        den = m.denoiser
        tests = []
        # Zero-signal shortcuts at 1 and 4 steps, then the 8 flow-row levels.
        for a, b in [(0, 0), (0, 2)] + [(j, 3) for j in range(8)]:
            tau = a / 8
            inp = ((1 - tau) * noise[0] + tau * p, g, (1 - tau) * noise[1] + tau * v)
            codes = torch.full_like(ct["cmd"], M.shortcut_code(a, b, 8))
            hook = R.Hooks(slots, h, ct["fix"])
            yp = den.step(inp, codes, ct["cmd"], ctr, ct["fix"], ct["cache"], place=hook, pos=ct["pos"])[0][0]
            tests.append(yp[:, 0].float().clamp(-3, 3))
    result = torch.stack([p4, *tests])
    # Negative control: reference step at tau=0 repeated without ever using the current percept.
    ys = result.unflatten(1, (d, n))
    truth = p[:, 0].unflatten(0, (d, n))
    prev = lag.unflatten(0, (d, n))
    metrics = []
    for e in [ys - truth, ys - prev, ys - ys[:1], ys - ys.flip(1)]:
        metrics.append(e.square().mean((-1, -2)).mean(1))
    return torch.stack(metrics, -1).permute(1, 0, 2).cpu().numpy()


def summary():
    z = np.load(ROOT / "proxy.npz")
    a = z["a"]
    d = {}
    for j, k in enumerate(["true", "previous", "reference", "spread"]):
        for i, name in enumerate(z["names"]):
            d[k + "_" + name] = a[:, i, j]
        d[k + "_flowmean"] = a[:, 3:, j].mean(1)
    out = estimates(z["w"], d)
    for k in ("true", "previous", "reference", "spread"):
        print(k, *[round(out[k + "_" + name][0], 7) for name in [*z["names"], "flowmean"]])
    (ROOT / "proxy.json").write_text(json.dumps(out, indent=1) + "\n")


def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.45)
    sites = np.load(ROOT / "sites.npz")["sites"]
    m, h, old, original, _, _ = E.models(E.OUT / "final_1800.pt")
    m.belief.load_state_dict(original, strict=False)
    wlist = []
    pieces = []
    tic = time.monotonic()
    for w in np.unique(sites["w"]):
        if w % 6 == 0:
            gpu_check()
        x = data(int(w), m)
        s = sites[(sites["w"] == w) & np.isin(sites["tag"], ["4", "8", "32", "64", "128"])]
        t = s["s"]
        out = np.concatenate([batch(m, h, x, c, SEED + int(w) * 12 + j) for j, c in enumerate([t[:3], t[3:]])])
        pieces.append(out)
        wlist.extend([w] * len(out))
        if w % 12 == 0:
            print(w, round(time.monotonic() - tic, 2), int(torch.cuda.max_memory_allocated() / 2**20))
        if "--smoke" in sys.argv:
            print(out.mean(0))
            return
    names = ["sample4", "single", "first4"] + [f"tau_{i}" for i in range(8)]
    np.savez_compressed(ROOT / "proxy.npz", a=np.concatenate(pieces), names=names, w=wlist)
    summary()


if __name__ == "__main__":
    run()
