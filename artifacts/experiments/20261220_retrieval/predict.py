"""Do aligned command embeddings buy anything with only the real, available incoming command?"""

import sys, time, gc
import readers as R
from natural import Q, torch, RUN, config, np, save, estimates, SEEDS, gpu_check
from torch import nn

OPTIONS = ["independent", "shared", "initial"]


class Episodes(Q.Tape):
    def history(self, idx):
        a, b, info, ok = super().history(idx)
        t = self.end[idx] - 1
        assert (t >= self.first[idx]).all()
        return a, b, info, self.a[t, None].float().expand_as(ok)[..., None], ok


orig = R.attend


def item(layer, q, k, v, empty, ok, code, mode):
    d = q.shape[-1]
    q = nn.functional.normalize(q.float(), dim=-1) * d**0.5
    k = nn.functional.normalize(k.float(), dim=-1) * d**0.5
    z = (q[:, None] * (k + layer.time(code).float().view_as(k))).sum(-1) / d**0.5
    z = z + (layer.Q(layer.tag)[:, None] * layer.K(layer.events)).view(*k.shape[:3], 8).sum(-1) / 8**0.5
    return orig(layer, torch.ones_like(q[:, :, :1]), z[..., None], v, empty, ok, None, mode)


class Policy(R.Eye):
    def __init__(self, k):
        super().__init__("mod")
        self.cue = nn.Embedding(17, 64)
        self.Q = nn.Embedding(17, 32)
        self.K = nn.Embedding(17, 32)
        self.time = nn.Linear(32, 64, bias=False)
        nn.init.zeros_(self.time.weight)
        if k == "shared":
            self.K = self.Q
        if k == "initial":
            self.K.weight.data.copy_(self.Q.weight.data)

    def forward(self, x, past, mode="on", trace=False):
        a, b, info, pre, ok = past
        prev = pre[:, 0, 0].long()
        if mode == "shuffle":
            prev = (prev + 7) % 17
            mode = "on"
        self.tag = prev
        self.events = info[..., :17].argmax(-1)
        code = R.timing((info[..., 19].masked_fill(~ok, 0).float() * 6).exp().round())
        R.attend = lambda l, q, k, v, empty, mask, _, md: item(l, q, k, v, empty, mask, code, md)
        try:
            with torch.autocast("cuda", torch.bfloat16):
                y = super().forward(x, (a, b, info, ok), mode, trace, cue=prev)
        finally:
            R.attend = orig
        return y.float() if not trace else (y[0].float(), y[1].float())


def run(smoke):
    config()
    tic = time.monotonic()
    tr = Episodes("train")
    val = Episodes("valid", tr.stats)
    logs = {}
    for arm in OPTIONS:
        Q.Ask = lambda use: Policy(arm)
        for s in SEEDS[:1] if smoke else SEEDS:
            name = arm + str(s)
            path = RUN / f"predict_{name}.pt"
            if path.exists() and not smoke:
                z = torch.load(path, weights_only=True, map_location="cuda")
            else:
                z = Q.fit(s, True, tr, val, smoke)
                if not smoke:
                    torch.save(z, path)
            logs[name] = dict(at=z["at"], history=z["hist"])
            print(name, z["at"], round(time.monotonic() - tic, 1), flush=True)
    if smoke:
        return
    save("predict_train", logs)
    stats = tr.stats
    del tr, val
    gc.collect()
    d = Episodes("dev", stats)
    result = {}
    with torch.no_grad():
        for arm in OPTIONS:
            for seed in SEEDS:
                gpu_check()
                name = arm + str(seed)
                m = Policy(arm).cuda().eval()
                m.load_state_dict(
                    torch.load(RUN / f"predict_{name}.pt", map_location="cuda", weights_only=True)["state"]
                )
                for mode in ["on", "deny", "shuffle", "wrong"]:
                    y = []
                    for ix in torch.arange(len(d.rows), device="cuda").split(80):
                        z = m(d.rows_for(ix), d.history(ix), mode)
                        y.append((z.sum(2) / 0.125).softmax(1))
                    result[name + mode] = torch.cat(y).cpu().numpy()
    np.savez_compressed(RUN / "predict.npz", **result)
    summarize()


def summarize():
    p = {**dict(np.load(RUN / "natural.npz")), **dict(np.load(RUN / "predict.npz"))}

    def read(arm, mode="on"):
        z = np.stack([p[arm + str(s) + mode] for s in SEEDS]).astype(float)
        return z / z.sum(-1, keepdims=True)

    ep, t, reg, _, _, _, done, changed, dark, _ = np.load(Q.OLD / "sites_dev.npz")["rows"].T
    a = lambda k: Q.array("dev", k).astype(float)
    use = (reg & 1) != 0
    data = {}
    for arm in OPTIONS:
        q = read(arm)
        cmp = {k: read(k) for k in ("plain", "normclockmod", "independent")}
        cmp.update({k: read(arm, k) for k in ("deny", "shuffle", "wrong")})
        out = {}
        for k, v, m in [
            ("visual", (a("visual") + a("second")) / 2, use),
            ("first", a("visual"), use),
            ("second", a("second"), use),
            ("joint", a("multi")[:, :, 0], use),
            ("reward", a("outcome"), (changed > 0) & (done == 0)),
            ("death", a("continuation"), done > 0),
        ]:
            terms = {name: ((q - r)[:, m] * v[None, m]).sum(-1) for name, r in cmp.items()}
            out[k] = estimates(ep[m], {key: a.mean(0) for key, a in terms.items()})
            out[k]["seeds"] = {key: a.mean(1).tolist() for key, a in terms.items()}
        data[arm] = out
        print(arm, out["visual"]["plain"], out["joint"]["plain"], out["joint"]["independent"])
    save("predict", data)


if __name__ == "__main__":
    run("--smoke" in sys.argv)
