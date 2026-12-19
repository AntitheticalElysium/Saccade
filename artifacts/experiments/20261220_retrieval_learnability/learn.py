"""PLAN.md tests 0-2 on the CPU: Codex's associate.py arms, data, pairs, seeds and optimizer; Records and the loop ported
from cuda to cpu, fp32. Readers (Belief, attend, with_extra) are imported unchanged."""

import sys, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261220_retrieval"
sys.path.insert(0, str(SRC))
import readers as R                                                     # noqa: E402
import associate as A                                                   # noqa: E402

MM, query = R.MM, R.query
R.attend = A.with_extra                                                 # as associate.main


class Records:
    """readers.Records for the belief reader, on the CPU (same arrays, same bf16 storage)."""

    def __init__(self, role):
        d = dict(np.load(R.EYE / "run" / f"metadata_{role}.npz"))
        sites = np.load(query.OLD / f"sites_{role}.npz")["rows"]
        idx = np.flatnonzero(sites[:, 1] >= 37)
        j = d["latest"][idx, None] - np.arange(37, 5, -1)[None]
        assert (j >= d["first"][idx, None]).all()
        self.games = sites[idx, 0]
        self.y = torch.tensor(d["fix"][j, 1]).long()
        self.ix = torch.tensor(j).long()
        self.act = torch.tensor(d["action"]).long()
        self.out = torch.tensor(d["outcome"]).float()
        self.age = torch.arange(36, 4, -1)[None]
        self.flag = torch.ones(1, 32, dtype=torch.bool)
        ev = np.load(R.EYE / "run" / f"ev_{role}.npy", mmap_mode="r")
        self.x = torch.tensor(np.load(R.RUN / f"q_{role}.npy", mmap_mode="r")[idx]).float()
        data = np.load(R.RUN / f"rows_{role}.npy", mmap_mode="r")
        self.key = torch.tensor(np.asarray(data[:, 1296:])).to(torch.bfloat16)
        self.obs = torch.empty(len(data), MM.OBS, dtype=torch.bfloat16)
        for a in range(0, len(data), 16384):
            sl = slice(a, a + 16384)
            self.obs[sl] = torch.tensor(np.concatenate([data[sl, :1296], ev[sl, 256:]], 1)).to(torch.bfloat16)
        ix = 1296 + 576
        assert torch.equal(self.obs[self.ix[:64]].float()[..., ix: ix + 49].argmax(-1) % 7 + 1, self.y[:64])

    def inputs(self, ids):
        j = self.ix[ids]
        a, b = self.obs[j].float(), self.obs[j + 1].float()
        act = F.one_hot(self.act[j], 17).float()
        out = self.out[j]
        keys = torch.cat([self.key[j].float(), self.key[j + 1].float(), act], -1)
        rew = torch.stack([MM.symlog(out[..., 0]), out[..., 1]], -1)
        val = torch.cat([a, b, act, rew], -1)
        return self.x[ids], (keys, val, self.age.expand_as(j), self.flag.expand_as(j))


def pairs(d, seed):
    """associate.pairs, returned on the CPU."""
    rng = np.random.default_rng(seed)
    a = d.act[d.ix].numpy()
    flag = a[..., None] == np.arange(17)
    count = flag.sum(1)
    last = np.where(flag, np.arange(32)[None, :, None], -1).max(1)
    side = d.y.numpy()[np.arange(len(a))[:, None], last]
    ans = []
    for i in range(len(side)):
        L = np.where((side[i] < 4) & (count[i] > 0))[0]
        H = np.where((side[i] > 4) & (count[i] > 0))[0]
        if not len(L) or not len(H):
            continue
        for c in rng.permutation([rng.choice(L), rng.choice(H)]):
            ans.append((i, c, last[i, c], count[i, c], int(side[i, c] > 4)))
    v = np.array(ans)
    assert np.array_equal(v[::2, 0], v[1::2, 0]) and (v[::2, 4] != v[1::2, 4]).all()
    return torch.tensor(v).T


def build(arm, seed):
    """associate.train's construction, same draw order."""
    torch.manual_seed(seed)
    m = R.Belief(arm)
    m.cue = nn.Embedding(17, 128)
    width = 128 if "wide" in arm else 32                                 # 4 heads x 32 or x 8
    m.Q, m.K = nn.Embedding(17, width), nn.Embedding(17, width)
    if arm.startswith("paired"):
        m.K.weight.data.copy_(m.Q.weight.data)
    m.time = nn.Linear(32, 4 * 32, bias=False)
    nn.init.zeros_(m.time.weight)
    if "live" in arm:                                                    # amendment: probe decoder's last layer at its
        with torch.random.fork_rng(devices=[]):                          # default draw (its own seed), the read's output
            torch.manual_seed(seed + 1)                                  # projection still zero: one zero, as Phase 3
            m.decoder[-1].reset_parameters()
    return m


def call(m, d, c, ii, mode):
    row, cue, at, _, label = c[:, ii]
    x, h = d.inputs(row)
    m.tag, m.events = cue, d.act[d.ix[row]]
    o, w, *_ = m(x, h, mode, True, cue=cue)
    return o.float(), w[torch.arange(len(ii)), at]


@torch.no_grad()
def score(m, te, cv, mode="on"):
    m.eval()
    y, mass = map(torch.cat, zip(*[call(m, te, cv, ids, mode) for ids in torch.arange(cv.size(1)).split(512)]))
    m.train()
    ok = (y > 0) == cv[-1].bool()
    return {"accuracy": float(ok.float().mean()), "both": float(ok.view(-1, 2).all(1).float().mean()),
            "repeated": float(ok[cv[3] > 1].float().mean()), "peak": float(mass.amax(1).mean()),
            "target_mass_heads": mass.mean(0).tolist()}


def fit(tr, te, ct, cv, arm, seed, epochs, every):
    m = build(arm, seed)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    curve, tic = [], time.monotonic()
    for epoch in range(epochs):
        order = torch.randperm(ct.shape[1], generator=torch.Generator().manual_seed(seed * 400 + epoch))
        losses = []
        for ii in order.split(128):
            y, _ = call(m, tr, ct, ii, "on")
            loss = F.binary_cross_entropy_with_logits(y, ct[-1, ii].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        if (epoch + 1) % every == 0 or epoch + 1 == epochs:
            s = score(m, te, cv)
            s.update(epoch=epoch + 1, train_loss=float(np.mean(losses)), seconds=round(time.monotonic() - tic, 1))
            curve.append(s)
            print(arm, seed, s["epoch"], round(s["train_loss"], 4), round(s["accuracy"], 4), round(s["both"], 4),
                  round(s["peak"], 4), s["seconds"], flush=True)
    final = {mode: score(m, te, cv, mode) for mode in ("wrong", "deny")}
    return {"curve": curve, **final}


def main():
    group = sys.argv[1]                                                  # "legible" (tests 0, 1, 3) or "time" (test 2)
    torch.set_num_threads(5)
    smoke = "--smoke" in sys.argv
    OUT = HERE / f"{group}.json"
    tr, te = Records("train"), Records("dev")
    ct, cv = pairs(tr, 41415), pairs(te, 81819)
    print("pairs", ct.shape[1], cv.shape[1], flush=True)
    if smoke:
        ct = ct[:, :1280]
    runs = {"legible": [("pairedwide", 9123, 12, 12)]
            + [(a, s, 12, 3) for a in ("separatewidefocus", "separatewidelive", "separatewidefocuslive") for s in R.SEEDS],
            "time": [("separatewide", s, 60, 6) for s in R.SEEDS]}[group]
    out = json.loads(OUT.read_text()) if OUT.exists() and not smoke else {}
    for arm, seed, epochs, every in runs[:1] if smoke else runs:
        name = f"{arm}_{seed}_{epochs}"
        if name in out:
            continue
        r = fit(tr, te, ct, cv, arm, seed, 1 if smoke else epochs, 1 if smoke else every)
        if not smoke:
            out[name] = dict(arm=arm, seed=seed, epochs=epochs, n=cv.shape[1], train=ct.shape[1], **r)
            OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
