"""Two-way access. No semantic supervision in training. Simulator content grades only."""

from .core import (
    torch,
    np,
    LASTDIR,
    RUN,
    log,
    write,
    guard,
    SEEDS,
    save,
    time,
    sys,
    mod,
    LAST,
    load,
    exists,
    se,
    OLD,
)
from torch import nn
from torch.nn import functional as F
from copy import deepcopy

dataset = mod(LAST + "dataset")
pan = mod(OLD.__package__ + ".panels")
geo = dict(np.load(LASTDIR / "run/camera.npz"))
K = geo["delta"]
KEEP = (K[:, None] == geo["offset"]).all(-1)
CELLS = geo["cells"]
COL = KEEP.argmax(0)
assert KEEP.sum() == len(CELLS)


def examples(role):
    if exists("inverse_" + role):
        return load("inverse_" + role)
    d = dataset.dataset(role, "actor")
    now = d["t"].numpy()
    old = d["old_time"][:, COL].numpy()
    last = d["new_time"][:, COL].numpy()
    use = (last >= 0) & (now[:, None] - last > 8)
    row, k = np.where(use)
    assert (old[use] == last[use]).all()
    inp = d["p"][row, CELLS[k]].numpy()
    ep = d["ep"][row].numpy()
    save("inverse_" + role, row=row, key=COL[k], cue=inp, ep=ep, slot=CELLS[k], delay=now[row] - last[use])
    return load("inverse_" + role)


class Bind(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.source = key

        def module(n):
            return nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 96), nn.SiLU(), nn.Linear(96, 64))

        self.q = module(16)
        self.k = module(16 if key == "old" else 64)
        self.beta = nn.Parameter(torch.tensor(2.3))

    def forward(self, q, stored):
        x = F.normalize(self.q(q.float()), dim=-1)
        y = F.normalize(self.k(stored.float()), dim=-1)
        return (x[:, None] * y).sum(-1) * self.beta.clamp(-2, 4.7).exp()


def prep(role):
    # Deduplicate history rows to avoid a GPU copy for all individual queries.
    x = examples(role)
    d = dataset.dataset(role, "actor")
    u, inv = np.unique(x["row"], return_inverse=True)
    return {
        **{k: torch.as_tensor(x[k]) for k in ["cue", "key"]},
        "idx": torch.tensor(inv),
        "old": d["old"][u],
        "store": d["store"][u],
        "valid": d["old_time"][u] >= 0,
        "rows": u,
    }


def logits(m, d, j, q=None, swap=False):
    i = d["idx"][j]
    x = d[m.source][i]
    mask = d["valid"][i]
    if swap:
        x = torch.where((mask & mask.flip(1))[..., None], x.flip(1), x)
    z = m(d["cue"][j] if q is None else q, x)
    assert mask.gather(1, d["key"][j, None]).all()
    return z.masked_fill(~mask, -torch.inf)


def path(key, s):
    return RUN / f"bind_{key}_{s}.pt"


def get(key, s):
    m = Bind(key)
    m.load_state_dict(torch.load(path(key, s), weights_only=True, map_location="cpu")["state"])
    return m.eval().requires_grad_(False)


def fit(key, s, tr, va):
    if path(key, s).exists():
        return
    tic = time.monotonic()
    torch.manual_seed(s)
    net = Bind(key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    top = 1.0e6
    hist = []
    for epoch in range(12):
        net.train()
        for j in torch.randperm(len(tr["idx"])).split(256):
            val = F.cross_entropy(logits(net, tr, j), tr["key"][j])
            opt.zero_grad(set_to_none=True)
            val.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        net.eval()
        with torch.no_grad():
            z = torch.cat([logits(net, va, j) for j in torch.arange(len(va["idx"])).split(256)])
            score = float(F.cross_entropy(z, va["key"]))
            hist.append([score, float((z.argmax(1) == va["key"]).float().mean())])
            if score < top:
                top = score
                at = epoch
                best = deepcopy(net.state_dict())
        if epoch - at >= 3:
            break
        if epoch in (0, 4, 8):
            log(key, s, epoch, hist[-1], round(time.monotonic() - tic, 1))
    torch.save(dict(state=best, epoch=at, history=hist), path(key, s))
    log("fit", key, s, at, hist[at], round(time.monotonic() - tic, 1))


def truth(role):
    # labels used post hoc. Score all earlier matched world slots, including those now off camera.
    if exists("labels_" + role):
        return load("labels_" + role)
    eps, L, st, off = pan.labels(role == "dev")
    d = dataset.dataset(role, "actor")
    x = examples(role)
    rr = np.unique(x["row"])
    e = d["ep"][rr].numpy()
    a = st[e] + d["t"][rr].numpy()
    p = L["s_pos"].astype(int)
    earlier = d["old_time"][rr].numpy()
    y = np.full(earlier.shape, -1, dtype="i2")
    for j in range(0, len(a), 1000):
        u, v = np.where(earlier[j : j + 1000] >= 0)
        u = u + j
        times = st[e[u]] + earlier[u, v]
        screen = p[a[u]] + K[v] - p[times]
        assert (np.abs(screen) <= [3, 4]).all()
        y[u, v] = L["s_view"][times, screen[:, 0] + 3, screen[:, 1] + 4]
    current = L["s_view"][a[np.searchsorted(rr, x["row"])]].reshape(-1, 63)[
        np.arange(len(x["slot"])), x["slot"]
    ]
    save("labels_" + role, past=y, now=current)
    return dict(past=y, now=current)


def cues():
    if exists("cues"):
        return load("cues")
    x = examples("train")
    y = truth("train")["now"]
    r = np.random.default_rng(905252)
    samples = []
    for v in range(17):
        ids = np.where(y == v)[0]
        if not len(ids):
            samples.append(np.zeros((64, 16), np.float16))
        else:
            samples.append(x["cue"][r.choice(ids, 64, replace=len(ids) < 64)])
    save("cues", values=np.stack(samples), count=np.bincount(y, minlength=17))
    return load("cues")


@torch.no_grad()
def evaluate():
    guard()
    ext = cues()
    x = examples("dev")
    d = prep("dev")
    labs = truth("dev")
    e = x["ep"]
    n = len(e)
    row = d["idx"].numpy()
    pred = labs["past"][row]
    y = labs["now"]
    actual = x["key"]
    v = d["valid"][row].numpy()
    usable = (ext["count"][y] > 0) & (y > 1) & (pred[np.arange(n), actual] == y)
    cue = torch.tensor(ext["values"][y, np.random.default_rng(55221).integers(64, size=n)])
    common = dict(ep=e, now=y, exact=actual, eligible=usable, load=v.sum(1))
    stats = {}
    chance = (pred == y[:, None]).sum(-1) / v.sum(1)
    for mode in ["old", "store", "cosine"]:
        fits = [get(mode, s) for s in SEEDS] if mode != "cosine" else []
        for label, override, swap in [("actual", None, False), ("foreign", cue, False), ("moved", cue, True)]:
            picks = []
            for j in torch.arange(n).split(256):
                h = d["idx"][j]
                if fits:
                    z = torch.stack(
                        [logits(m, d, j, override[j] if override is not None else None, swap) for m in fits]
                    ).mean(0)
                else:
                    query = d["cue"][j] if override is None else override[j]
                    mem = d["old"][h].float()
                    ok = d["valid"][h]
                    if swap:
                        mem = torch.where((ok & ok.flip(1))[..., None], mem.flip(1), mem)
                    z = F.cosine_similarity(query.float()[:, None], mem, dim=-1).masked_fill(~ok, -torch.inf)
                picks.append(z.argmax(1).numpy())
            a = np.concatenate(picks)
            good = pred[np.arange(n), a] == y
            name = mode + "_" + label
            common[name] = a
            stats[name] = dict(
                address=se(e, a == actual, reference=1 / v.sum(1)),
                kind=se(e, good, usable, chance),
                distinct=se(e, good, usable & (chance < 0.1), chance),
                long=se(e, good, usable & (x["delay"] > 64), chance),
                by_label={str(k): se(e, good, usable & (y == k), chance) for k in np.unique(y)},
            )
            log(name, stats[name]["address"]["mean"], stats[name]["kind"]["mean"])
    save("recall", **common)
    write("recall", stats)


if __name__ == "__main__":
    if "--report" not in sys.argv:
        tr, va = prep("train"), prep("valid")
        log("sizes", len(tr["idx"]), len(va["idx"]))
        for seed in SEEDS:
            for key in ["old", "store"]:
                fit(key, seed, tr, va)
        del tr, va
    evaluate()
