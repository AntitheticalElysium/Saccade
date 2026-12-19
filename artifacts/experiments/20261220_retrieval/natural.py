"""Fresh, independent gaze fits with ordinary visual and joint outcome credit alone. No address labels or initialization."""

from readers import torch, query as Q, Eye, np, ROOT, RUN, gpu_check, config, save, SEEDS
import gc, sys, time
from grade import estimates

Base = Q.Ask


class AmpEye(Eye):
    def forward(self, *args, **kw):
        with torch.autocast("cuda", torch.bfloat16):
            res = super().forward(*args, **kw)
        return res.float() if torch.is_tensor(res) else (res[0].float(), res[1].float())


class AmpPlain(Base):
    def forward(self, *args, **kw):
        with torch.autocast("cuda", torch.bfloat16):
            res = super().forward(*args, **kw)
        return res.float() if torch.is_tensor(res) else (res[0].float(), res[1].float())


def build(variant):
    return AmpPlain(False) if variant == "plain" else AmpEye(variant)


OPTIONS = ["plain", "base", "normclock", "normclockmod", "mod", "clockmod"]


def train(smoke):
    config()
    tr = Q.Tape("train")
    val = Q.Tape("valid", tr.stats)
    tic = time.monotonic()
    rec = {}
    for arm in OPTIONS:
        Q.Ask = lambda use: build(arm)
        for seed in SEEDS[:1] if smoke else SEEDS:
            gpu_check()
            key = arm + str(seed)
            path = RUN / f"natural_{key}.pt"
            if path.exists() and not smoke:
                z = torch.load(path, weights_only=True, map_location="cuda")
            else:
                z = Q.fit(seed, arm != "plain", tr, val, smoke)
                if not smoke:
                    torch.save(z, path)
            rec[key] = dict(arm=arm, seed=seed, epoch=z["at"], history=z["hist"])
            print(
                key,
                z["at"],
                round(time.monotonic() - tic, 1),
                int(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
    if not smoke:
        save("fits", rec)
    stats = tr.stats
    del tr, val
    gc.collect()
    torch.cuda.empty_cache()
    if smoke:
        return
    d = Q.Tape("dev", stats)
    outputs = {}
    with torch.no_grad():
        for arm in OPTIONS:
            for seed in SEEDS:
                gpu_check()
                key = arm + str(seed)
                net = build(arm).cuda().eval()
                net.load_state_dict(
                    torch.load(RUN / f"natural_{key}.pt", map_location="cuda", weights_only=True)["state"]
                )
                for kind in ["on"] if arm == "plain" else ["on", "deny", "wrong"]:
                    parts = []
                    blank = []
                    for j in torch.arange(len(d.rows), device="cuda").split(80):
                        y, m = net(d.rows_for(j), d.history(j) if arm != "plain" else None, kind, True)
                        parts.append((y.sum(2) / 0.125).softmax(1))
                        if arm != "plain":
                            blank.append(1 - m.sum(1))
                    outputs[key + kind] = torch.cat(parts).cpu().numpy()
                    if kind == "on" and blank:
                        outputs[key + "blank"] = torch.cat(blank).cpu().numpy()
                print("scored", key, flush=True)
    np.savez_compressed(RUN / "natural.npz", **outputs)
    summarize()


def summarize():
    pol = dict(np.load(RUN / "natural.npz"))
    ep, t, reg, _, _, _, done, changed, dark, _ = np.load(Q.OLD / "sites_dev.npz")["rows"].T
    a = lambda k: Q.array("dev", k).astype(float)

    def read(arm, mode="on"):
        v = np.array([pol[arm + str(i) + mode] for i in SEEDS], float)
        if mode != "blank":
            assert (v >= 0).all() and np.isfinite(v).all()
            v /= v.sum(-1, keepdims=True)
        return v

    plain = read("plain")
    ordinary = (reg & 1) != 0
    visual = (a("visual") + a("second")) / 2
    joint = a("multi")[:, :, 0]
    rec = {}
    retained = {}
    for arm in OPTIONS[1:]:
        q = read(arm)
        contrasts = {
            "plain": plain,
            "deny": read(arm, "deny"),
            "wrong": read(arm, "wrong"),
            "published": a("published")[None],
            "base": read("base"),
        }
        effects = {}
        for name, y, use in [
            ("visual", visual, ordinary),
            ("first", a("visual"), ordinary),
            ("second", a("second"), ordinary),
            ("joint", joint, ordinary),
            ("reward", a("outcome"), (changed > 0) & (done == 0)),
            ("death", a("continuation"), done > 0),
            ("revisit", visual, (reg & 16) != 0),
            ("long", visual, (t >= 128) & ordinary),
        ]:
            per = {k: ((q[:, use] - v[:, use]) * y[None, use]).sum(-1) for k, v in contrasts.items()}
            for base, arr in per.items():
                retained[f"{arm}_{name}_{base}"] = arr
            retained[f"{name}_games"] = ep[use]
            stats = estimates(ep[use], {k: v.mean(0) for k, v in per.items()})
            stats["seeds"] = {k: v.mean(1).tolist() for k, v in per.items()}
            effects[name] = stats
        rec[arm] = dict(
            scores=effects,
            blank=read(arm, "blank").mean(1).tolist(),
            tv={
                k: (abs(q[:, ordinary] - v[:, ordinary]).sum(-1) / 2).mean(1).tolist()
                for k, v in contrasts.items()
            },
        )
        print(
            arm,
            "v",
            effects["visual"]["plain"],
            "out",
            effects["joint"]["plain"],
            "wrong",
            effects["joint"]["wrong"],
        )
    np.savez_compressed(ROOT / "eye_scores.npz", **retained)
    save("natural", rec)


if __name__ == "__main__":
    train("--smoke" in sys.argv)
