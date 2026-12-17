"""Compare remembered sensory events with imagined option-side retrieval. No class labels or chosen time/position."""

from .core import torch, np, load, save, log, time, cat, write, SEEDS, RUN, guard
from . import episodes, learn, relate
from torch import nn
import torch.nn.functional as F
from copy import deepcopy


def table(key):
    x = load("lesson" if key == "education" else "hidden_games")
    steps = [26, 62] if key == "education" else [26, 62, 142]
    size = len(steps)
    end = x["terminal"]
    r = x["raw"] * ((end.cumsum(-1) - end) == 0)
    values = (r * 0.997 ** np.arange(5)).sum(-1).mean(-1)
    if key == "hidden_game":
        np.testing.assert_allclose(values, x["y"], rtol=0.0001, atol=0.0001)
    ok = x["keep"] if key == "education" else x["equal"]
    ii = np.arange(len(x["ep"]) * size)
    return dict(
        y=values.reshape(-1, 2).astype("f"),
        r=r.mean(-2).reshape(-1, 2, 5).astype("f"),
        a=x["plans"].astype(int).repeat(size, 0),
        t=np.tile(steps, len(x["ep"])),
        e=np.repeat(x["serial"], size),
        ok=ok.reshape(-1),
        opposite=(ii // size ^ 2) * size + ii % size,
        flip=(ii // size ^ 1) * size + ii % size,
    )


def groups(d, t, tag):
    # Group identical command and reward pairs in the eligible past. All commands use the same sensory features.
    a = d["command"]
    y = d["pay"].copy()
    if tag == "no_reward":
        y[:] = 0
    n = len(a)
    width = a.shape[1]
    pairs = np.stack([a.astype("f"), y], 2)
    keys, j = np.unique(pairs.reshape(-1, 2), axis=0, return_inverse=True)
    # Use local dense group IDs per sequence to cap the cost independently of global reward precision.
    tags = np.stack([np.unique(z, return_inverse=True)[1] for z in j.reshape(n, width)])
    h = tags.max() + 1
    labels = np.zeros((n, h, 2), "f")
    labels[np.arange(n)[:, None], tags] = pairs
    use = np.arange(width)[None, :] < t[:, None]
    if tag == "eight":
        use &= t[:, None] - np.arange(width)[None, :] <= 8
    if tag == "omit":
        use[:, 0] = False
    mat = (np.arange(h)[None, :, None] == tags[:, None, :]) & use[:, None, :]
    return torch.tensor(labels), torch.tensor(mat).float()


def prepare(key):
    nd = 896 if key == "education" else 256
    a = cat([load(f"prior_{key}_{j:04d}") for j in range(0, nd, 4)])
    tv = table(key)
    cv = load("lesson" if key == "education" else "hidden_games")
    np.testing.assert_array_equal(a["ep"], cv["ep"])
    size = len(tv["t"]) // len(a["pay"])
    rows = np.arange(len(tv["t"])) // size
    return a, tv, size, rows


@torch.no_grad()
def pack(bank, query, ts, rows, rev, s, variant, tag, indices):
    m = relate.binding(s, variant == "random")
    raw = query["score"][indices]
    t = ts[indices]
    r = rows[indices]
    local = {k: bank[k][r] for k in ("command", "pay")}
    labels, mat = groups(local, t, tag)
    keys = torch.tensor(query[variant][indices]).float()
    if tag == "exchange":
        keys = keys.flip(1)
    data = []
    for j in torch.arange(len(t)).split(32):
        if tag == "switch":
            take = rows[rev[indices[j.numpy()]]]
        else:
            take = r[j.numpy()]
        x = torch.tensor(bank["sensory"][take, :-1]).float()
        if tag in ("first", "rest"):
            restored = torch.tensor(bank["sensory"][rows[rev[indices[j.numpy()]]], :-1]).float()
            if tag == "first":
                x[:, 0] = restored[:, 0]
            else:
                x[:, 1:] = restored[:, 1:]
        z = F.normalize(m.q(x), dim=-1)
        # exact sum over eligible events in each group
        events = (mat[j] @ z.flatten(2)).view(len(j), mat.size(1), 81, -1)
        feat = keys[j].flatten(1, 3) @ events.flatten(1, 2).transpose(1, 2)
        data.append(feat.reshape(len(j), 30, -1, 81).transpose(1, 2).contiguous().half())
        if len(data) == 1:
            score = labels[j][:, :, 0] * 0.353 + labels[j][:, :, 1]
            w = score.exp()
            left = w[:, :, None, None] * events
            right = (w[:, None, :] @ mat[j]).transpose(1, 2)[:, :, :, None] * z
            torch.testing.assert_close(left.sum(1), right.sum(1), rtol=0.0002, atol=0.0002)
    return {"q": torch.cat(data), "labels": labels, "n": mat.sum(2), "raw": torch.tensor(raw)}


class Match(nn.Module):
    def __init__(self):
        super().__init__()
        self.cmd = nn.Embedding(17, 8)
        self.event = nn.Sequential(nn.Linear(9, 24), nn.Tanh(), nn.Linear(24, 1))
        self.null = nn.Parameter(torch.zeros(()))
        self.head = nn.Sequential(
            nn.Linear(3 * 81 + 9, 64), nn.SiLU(), nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, f, i, empty=False):
        tags = f["labels"][i]
        s = self.event(torch.cat([self.cmd(tags[:, :, 0].long()), tags[:, :, 1:]], -1)).squeeze(-1)
        w = s.exp()
        norm = (w * f["n"][i]).sum(1, keepdims=True) + self.null.exp()
        k = f["q"][i].float().flatten(2)
        features = ((w / norm)[:, None] @ k).reshape(len(i), 2, 5, -1)
        if empty:
            features *= 0
        raw = f["raw"][i]
        y = self.head(torch.cat([features, raw[..., None], self.cmd(x["a"][i])], -1)).squeeze(-1) + raw
        return (y * 0.997 ** torch.arange(5)).sum(-1), y


@torch.no_grad()
def predict(model, x, f, i, empty=False):
    out = [model(x, f, t, empty) for t in i.split(128)]
    return tuple(torch.cat(k) for k in zip(*out))


def fit(x, f, s, variant):
    torch.manual_seed(s + 681)
    m = Match()
    path = RUN / f"matching_{s}_{variant}.pt"
    if not path.exists():
        tr = torch.where(x["ok"] & (x["e"] < 512))[0]
        va = torch.where(x["ok"] & (x["e"] >= 512) & (x["e"] < 640))[0]
        opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.005)
        top = np.inf
        hist = []
        for e in range(36):
            for i in tr[torch.randperm(len(tr))].split(96):
                opt.zero_grad(set_to_none=True)
                loss = episodes.objective(x, i, m(x, f, i))
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            err = float(episodes.objective(x, va, predict(m, x, f, va)))
            hist.append(err)
            if err < top:
                top = err
                at = e
                w = deepcopy(m.state_dict())
            if e - at >= 6:
                break
        torch.save(dict(hist=hist, state=w, at=at), path)
        log("fit", s, variant, at, top)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
    return m.eval()


def main():
    tic = time.monotonic()
    for key in ["education", "hidden_game"]:
        bank, base, _, rows = prepare(key)
        n = len(rows)
        sel = np.flatnonzero(base["e"] >= 512) if key == "education" else np.arange(n)
        for order, (s, model_s) in enumerate(zip(SEEDS, episodes.SEEDS)):
            guard()
            query = load(f"bridge_{key}_{model_s}")
            full = {k: torch.as_tensor(v) for k, v in base.items()}

            def calc(mode, tag, idx):
                return pack(bank, query, base["t"], rows, base["opposite"], s, mode, tag, idx)

            out = {}
            name = f"match_{key}_{s}"
            if (RUN / (name + ".npz")).exists():
                continue
            for v in ["learned", "random"]:
                if key == "education":
                    fact = calc(v, "intact", np.arange(n))
                    m = fit(full, fact, s, v)
                    out[v] = predict(m, full, fact, torch.tensor(sel))[0].numpy()
                    if v == "learned":
                        out["empty"] = predict(m, full, fact, torch.tensor(sel), True)[0].numpy()
                    del fact
                else:
                    assert (RUN / f"matching_{s}_{v}.pt").exists()
                    m = fit(full, None, s, v)
                if v == "random" and key == "education":
                    continue
                x = {k: v2[sel] for k, v2 in full.items()}
                idx = torch.arange(len(sel))
                controls = ["intact"] if key == "hidden_game" else []
                if v == "learned":
                    controls += ["switch", "first", "rest", "no_reward", "exchange", "eight", "omit"]
                for tag in controls:
                    b = calc(v, tag, sel)
                    out[tag if tag != "intact" else v] = predict(m, x, b, idx)[0].numpy()
                    if v == "learned" and tag == "intact":
                        out["empty"] = predict(m, x, b, idx, True)[0].numpy()
                    del b
            out["self"] = (query["score"][sel] * 0.997 ** np.arange(5)).sum(-1)
            save(name, sel=sel, **out)
            log(name, round(time.monotonic() - tic, 1))
        grade(key)


def grade(key):
    data = [load(f"match_{key}_{s}") for s in SEEDS]
    a = data[0]["sel"]
    tab = table(key)
    values = {k: np.stack([u[k] for u in data]) for k in data[0] if k != "sel"}
    d = {k: v[a] for k, v in tab.items()}
    for k in ["flip", "opposite"]:
        d[k] = d[k] - a[0]
    report = {}
    for name, keep in (
        [("validation", d["e"] < 640), ("transfer", d["e"] >= 640)]
        if key == "education"
        else [("replicate", d["e"] >= 0)]
    ):
        report[name] = {}
        for j in np.unique(d["t"]):
            rows = learn.summarize({**d, "ok": d["ok"] & keep}, values, j)
            report[name][int(j)] = rows
            log(name, j, [(k, round(v["correct"]["mean"], 3)) for k, v in rows.items()])
    write("matched_" + key, report)


if __name__ == "__main__":
    main()
