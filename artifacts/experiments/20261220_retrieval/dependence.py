"""Where does a natural gaze head get any apparent benefit? Hold the acquired tape, queries and costs fixed."""

from natural import Q, torch, RUN, SEEDS, np, config, save, build, estimates, gpu_check
import readers
import time

orig = readers.attend


def examine(net, d, mode="intact", constant=None):
    scores = []
    replies = []
    info = []
    for j in torch.arange(len(d.rows), device="cuda").split(80):
        x = d.rows_for(j)
        h = d.history(j)

        def retained(layer, q, k, v, empty, ok, code, kind):
            answer, w = orig(layer, q, k, v, empty, ok, code, kind)
            n, t = ok.shape
            i = torch.arange(t, device="cuda")[None]
            lengths = ok.sum(1)[:, None]
            end = lengths - 1
            age = 5 + end - i

            if mode == "collapse":
                latest = v[torch.arange(n, device="cuda"), end[:, 0]]
                answer = (w.sum(1)[:, :, None] * latest.float()).flatten(1)
            if mode.startswith("rotate"):
                # Age of observation i+1. Preserve rows through the named delay, permute older values only.
                keep = int(mode[6:])
                m = (lengths - (keep - 4)).clamp(min=0)
                ix = torch.where(i < m, (i + m // 2) % m.clamp_min(1), i)
                assert ((ix < lengths) | ~ok).all()
                answer = (
                    (w[..., None] * v[torch.arange(n, device="cuda")[:, None], ix].float()).sum(1).flatten(1)
                )
            info.append(
                torch.stack(
                    [
                        w.sum(1),
                        (w * (age == 5)[..., None]).sum(1),
                        (w * (age > 8)[..., None]).sum(1),
                        (w * (age > 32)[..., None]).sum(1),
                        w.amax(1),
                    ],
                    1,
                ).cpu()
            )
            replies.append(answer.float().cpu())
            if mode == "constant":
                answer = constant.expand_as(answer)
            return answer, w

        readers.attend = retained
        try:
            y = net(x, h)
        finally:
            readers.attend = orig
        scores.append((y.sum(2) / 0.125).softmax(1))
    return torch.cat(scores).cpu().numpy(), torch.cat(replies).mean(0).cuda(), torch.cat(info).numpy()


@torch.no_grad()
def run():
    config()
    st = torch.load(RUN / "natural_plain9123.pt", map_location="cuda", weights_only=True)["stats"]
    val = Q.Tape("valid", st)
    dev = Q.Tape("dev", st)
    previous = dict(np.load(RUN / "natural.npz"))
    ep, t, reg, _, _, _, done, changed, _, _ = dev.rows.T
    unif = (reg & 1) != 0
    get = lambda k: Q.array("dev", k).astype(float)
    scores = dict(
        death=(get("continuation"), done > 0),
        reward=(get("outcome"), (changed > 0) & (done == 0)),
        joint=(get("multi")[:, :, 0], unif),
        visual=((get("visual") + get("second")) / 2, unif),
    )
    results = {}
    tic = time.monotonic()
    for arm in ["base", "normclockmod", "clockmod"]:
        p = {k: [] for k in ["collapse", "rotate8", "rotate32", "constant", "wrong", "deny"]}
        ages = []
        for seed in SEEDS:
            gpu_check()
            a = build(arm).cuda().eval()
            key = arm + str(seed)
            a.load_state_dict(
                torch.load(RUN / f"natural_{key}.pt", weights_only=True, map_location="cuda")["state"]
            )
            _, mean, _ = examine(a, val)
            ref, _, trace = examine(a, dev)
            np.testing.assert_allclose(ref, previous[key + "on"], atol=1e-6)
            ages.append(trace.mean(0))
            for mode in p:
                b = previous[key + mode] if mode in ("wrong", "deny") else examine(a, dev, mode, mean)[0]
                p[mode].append(ref.astype(float) - b)
            print(arm, seed, round(time.monotonic() - tic, 1), flush=True)
        out = {"mass": np.stack(ages).tolist()}
        for k, (score, eligible) in scores.items():
            values = {mode: (np.array(d)[:, eligible] * score[None, eligible]).sum(-1) for mode, d in p.items()}
            out[k] = estimates(ep[eligible], {mode: z.mean(0) for mode, z in values.items()})
            out[k]["seeds"] = {mode: z.mean(1).tolist() for mode, z in values.items()}
        results[arm] = out
        print(arm, "death", out["death"]["rotate8"], out["death"]["constant"])
    save("dependence", results)


if __name__ == "__main__":
    run()
