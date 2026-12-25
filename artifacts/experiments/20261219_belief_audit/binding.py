"""Where does the natural key point when the blank alternative is removed? Diagnostics only."""

from archive import ROOT, RUN, HISTORY, NATIVE, save
from counts import CHOICES
from beliefs import E, MM, R, T, DEV, torch, temporal, DG, M, load
import numpy as np
import time
import sys


def set_labels(w, x, cs):
    g, j = divmod(w, 24)
    lab = dict(np.load(HISTORY / "run" / f"logged{g}.npz"))
    available = []
    for c in cs:
        tag = c["tag"]
        f = "raw" if tag == "drink" else "food"
        delta = lab["d" if tag == "drink" else "f"][j]
        pre = lab[f][j]
        choices = CHOICES[tag]
        exact = (np.minimum(choices, 9 - pre[:, None]) == delta[:, None]).sum(1) == 1
        ix = lab["time"][j]
        prior = x.z["life"][ix] < x.z["life"][c["t"]]
        rows = ix[prior & exact & lab[tag][j] & ~lab["dead"][j]]
        assert c["source"] in rows
        flag = np.zeros(x.n - 1, bool)
        flag[rows] = True
        available.append(flag)
    return torch.tensor(np.stack(available), device=DEV)


@torch.no_grad()
def runworld(m, x, w, cs, flag, step):
    b = m.belief
    st = b.initial(1, DEV)
    exp = MM.Experience(x, x.z)

    def to(a):
        return torch.tensor(a, device=DEV)

    times = to([c["t"] for c in cs])
    source = to([c["source"] for c in cs])
    record = m.record.zero(1, DEV)
    reset = to(x.z["first"])
    reward = to(x.z["reward"])
    end = to(x.z["done"])
    actions = to(x.z["act"]).long()
    ret = []
    for a in range(0, int(times.max()) + 1, 256):
        ts = torch.arange(a, min(a + 256, x.n), device=DEV)
        ix = torch.where((times >= a) & (times < a + len(ts)))[0]
        first = reset[ts][None]
        q = M.Percept(x.p[ts][None].float(), x.g[ts][None].float(), x.v[ts][None].float(), x.fix[ts][None])
        with T.autocast(DEV, m.cfg):
            _, rs = m.record.scan(q.p, first, record)
            record = rs[:, -1].clone()
            tok = b.tokens(b.percept_embed(q, rs), reward[ts][None], end[ts][None], actions[ts][None])
            lo, st = temporal(b, tok, st, first.long().cumsum(1).repeat_interleave(2, dim=1), range(3))
            if not len(ix):
                continue
            s = MM.store_context(b, [exp], ts[None], torch.ones_like(first))
            wt, z, null = DG.weights(b.read, lo, tok, s)
            ind = times[ix] - a
            mask = s.mask[0, ind]
            valid = flag[ix, : mask.shape[1]]
            assert (valid <= mask).all()
            row = torch.arange(len(ix), device=DEV)
            att = wt[0, :, ind].transpose(0, 1)
            truth = att[row, :, source[ix]]
            actual = (att * valid[:, None]).sum(-1)
            lost = 1 - att.sum(-1)
            raw = z[0, :2, ind].transpose(0, 1).masked_fill(~mask[:, None], -torch.inf)
            renorm = raw.softmax(-1)
            mass = (renorm * valid[:, None]).sum(-1)
            count = mask.sum(1)
            unif = valid.sum(1) / count
            best = raw.masked_fill(~valid[:, None], -torch.inf).amax(-1)
            rank = (raw > best[:, :, None]).sum(-1) + 1
            rank1 = rank == 1
            opening = raw.logsumexp(-1) - null[0, :, ind].T
            info = dict(
                w=torch.full_like(ix, w),
                i=ix,
                t=times[ix],
                count=count,
                choices=valid.sum(1),
                uniform=unif,
                designated=truth,
                earlier=(att * s.earlier[0, ind, None]).sum(-1),
                blank=lost,
                any_match=actual,
                without_blank=mass,
                top_hit=rank1,
                rank=rank,
                gap=opening,
                factual=to([int(min(9, c["before"] + NATIVE[c["tag"]]) == c["after"]) for c in cs])[ix],
            )
            ret.append({k: v.detach().cpu().numpy() for k, v in info.items()})
    return {k: np.concatenate([r[k] for r in ret]) for k in ret[0]}


def run():
    tic = time.monotonic()
    m, _, _, _, _, _ = load()
    paths = E.OUT
    weights = {
        k: torch.load(paths / f"final_{k}.pt", map_location="cpu", weights_only=False, mmap=True)["belief"]
        for k in [600, 1200, 1800]
    }
    worlds = np.unique(np.load(ROOT / "counters.npz")["world"])
    for w in worlds:
        path = RUN / f"match{w}.npz"
        if path.exists():
            continue
        cs = E.cases(w)
        x = R.device(R.data(int(w)))
        x.model = m
        flag = set_labels(w, x, cs)
        res = {}
        for k in weights:
            m.belief.load_state_dict(weights[k])
            r = runworld(m, x, int(w), cs, flag, k)
            res.update({f"{k}_{name}": v for name, v in r.items()})
        np.savez_compressed(path, **res)
        print(
            w,
            len(cs),
            round(time.monotonic() - tic, 1),
            int(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
        del x


def summary():
    if "--report" in sys.argv:
        z = dict(np.load(ROOT / "binding.npz"))
    else:
        worlds = np.unique(np.load(ROOT / "counters.npz")["world"])
        files = [dict(np.load(RUN / f"match{w}.npz")) for w in worlds]
        z = {k: np.concatenate([row[k] for row in files]) for k in files[0]}
        np.savez_compressed(ROOT / "binding.npz", **z)
    out = {}
    labels = np.load(ROOT / "counters.npz")
    for k in [600, 1200, 1800]:
        a = {q.split("_", 1)[1]: s for q, s in z.items() if q.startswith(str(k) + "_")}
        assert len(a["w"]) == 752
        out[k] = {
            name: dict(mean=y.mean(0), med=np.median(y, axis=0), max=y.max(0))
            for name, y in a.items()
            if name not in ["w", "i", "t", "factual"]
        }
        order = np.lexsort((a["i"], a["w"]))
        assert np.array_equal(a["w"][order], labels["world"]) and np.array_equal(a["t"][order], labels["t"])
        out[k]["by_event"] = {}
        for name in ["drink", "cow", "plant"]:
            ix = order[labels["tag"] == name]
            out[k]["by_event"][name] = dict(
                n=len(ix),
                top=a["top_hit"][ix].sum(0),
                mass=a["any_match"][ix].mean(0),
                conditional=a["without_blank"][ix].mean(0),
                uniform=float(a["uniform"][ix].mean()),
            )
        print(
            k,
            "actual",
            a["any_match"].mean(0),
            "without blank",
            a["without_blank"].mean(0),
            "uniform",
            a["uniform"].mean(),
            "top",
            a["top_hit"].sum(0),
            "median gap",
            np.median(a["gap"], axis=0),
        )
    save("binding", out)


if __name__ == "__main__":
    if "--report" not in sys.argv:
        run()
    summary()
