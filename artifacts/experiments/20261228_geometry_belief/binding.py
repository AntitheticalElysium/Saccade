"""Inject a signed observation once in the frozen walk. Query a single recurrent state later.
An experimental readout, separable from the ability of the agent to retrieve its own candidates.
"""

import sys, time, argparse, copy, json, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import evidence as E
from deck import DECK, ORDER, KEYS, TIMES
from native import M, network, OUT, PICK, sha

ROOT = Path(__file__).resolve().parent
TRIALS = OUT / "fits"
D = 24
H = (0, 4, 8, 16, 32, 64)
BATCH = 32


def seal_cues():
    """The unmodified percept-plus-record embedding. Its PCA basis uses only training walks."""
    x = torch.from_numpy(
        np.stack(
            [np.stack([np.load(OUT / f"native2/{g}-{j}.npz")["emb"][PICK] for j in range(24)]) for g in ORDER]
        )
    ).float()
    train = x[:10].reshape(-1, x.shape[-1]).double()
    mu = train.mean(0)
    d = train - mu
    val, proj = torch.linalg.eigh(d.T @ d / len(train))
    assert val[-D] > 0.0001
    basis = proj[:, -D:] / val[-D:].sqrt()
    cue = F.normalize((x.double() - mu) @ basis, dim=-1).float()
    torch.save(dict(code=cue, mu=mu, basis=basis), DECK / "cues.pt")
    print("codes", list(cue.shape), float((val[-D:].sum() / val.sum())), flush=True)


class Context:
    def __init__(self, m, groups):
        self.src = {
            g: {k: np.load(DECK / f"{k}_{g}.npy", mmap_mode="r") for k in ["x", "carry"]} for g in groups
        }
        assert all((DECK / f"{g}.json").exists() for g in groups)
        state = m.initial(1, "cpu")
        self.shapes = [tuple(getattr(state, k).shape[1:]) for k in KEYS]
        self.sizes = [math.prod(n) for n in self.shapes]

    def unpack(self, x):
        return M.Mamba3Carry(
            *(part.reshape(-1, *shape) for part, shape in zip(x.split(self.sizes, -1), self.shapes))
        )

    def pull(self, stream, times, delay):
        g, j = np.divmod(stream.numpy(), 24)
        t = times.numpy()
        c0 = (t - TIMES[0]) // 8
        assert np.array_equal(TIMES[c0], t)
        order = 2 * t[:, None] + np.arange(2 * delay + 1)
        x = np.empty((len(t), order.shape[1], 256), np.float16)
        c = np.empty((len(t), sum(self.sizes)), np.float16)
        for a in np.unique(g):
            i = np.flatnonzero(g == a)
            x[i] = self.src[a]["x"][j[i, None], order[i]]
            c[i] = self.src[a]["carry"][j[i], c0[i]]
        return torch.from_numpy(x).float(), self.unpack(torch.from_numpy(c).float())


def assemble(groups, case, seed):
    a = E.load(groups, case, "correct")
    b = E.load(groups, case, "estimated")
    assert all(torch.equal(a[k], b[k]) for k in ("j", "t", "s", "error", "kind", "relation", "g"))
    scores = []
    for data, name in [(a, "correct"), (b, "estimated")]:
        s = torch.load(E.files(name, seed), map_location="cpu", weights_only=True)
        scores.append(E.guess(data, s))
    q = {k: v for k, v in a.items() if k != "features"}
    q["message"] = torch.stack(scores, 1)
    q["file"] = q["relation"] + q["error"]
    q["id"] = 24 * q["g"] + q["j"]
    cue = torch.load(DECK / "cues.pt", map_location="cpu", weights_only=True)["code"]
    which = torch.tensor([ORDER.index(x) if x in ORDER else -1 for x in range(max(ORDER) + 1)])[q["g"]]
    q["cue"] = cue[which[:, None], q["j"][:, None], q["s"] // 8]
    assert (q["s"] % 8 == 7).all() and q["file"].shape == q["message"][:, 0].shape
    return q


class Model(nn.Module):
    def __init__(self, world, mode):
        super().__init__()
        self.mode = mode
        self.mixer = copy.deepcopy(world.mixers[-1]).requires_grad_(True)
        self.norm = copy.deepcopy(world.norms[-1])
        self.last = copy.deepcopy(world.final_norm)
        self.write = nn.Linear(4 * D, 256, bias=False)
        self.head = nn.Linear(256, D * 2, bias=False)
        nn.init.normal_(self.head.weight, std=0.003)

    def signal(self, cue, file, delta):
        # pooled comparison, with no privileged identity. A shared response has the
        # same load and receives one unlabelled set-average.
        if self.mode == "common":
            cue = torch.full_like(cue, D**-0.5)
        pos = file if self.mode == "direct" else torch.zeros_like(file)
        rep = torch.cat([pos / 1.7, delta / 0.35], -1)
        z = (cue.transpose(1, 2) @ rep).flatten(1) * math.sqrt(D / 2)
        return 34.0 * self.write(z)

    def answer(self, belief, cue):
        if self.mode == "common":
            cue = torch.full_like(cue, D**-0.5)
        field = self.head(belief).unflatten(-1, (D, 2))
        v = cue[:, None] @ field
        return (1.7 if self.mode == "direct" else 0.5) * v

    def forward(self, x, state, cue, file, delta, at=(4, 8), erase=False, mask=False):
        h = self.signal(cue, file, delta) if not mask else x.new_zeros(len(x), x.shape[-1])
        seq = torch.cat([(x[:, 0] + h)[:, None], x[:, 1:]], 1)
        if erase:
            # No previous state and no message can survive. Literal blank after the injection.
            rest = self.mixer(self.norm(seq[:, 1:]), self.mixer.initial(len(seq), "cpu"))[0]
            y = torch.cat([torch.zeros_like(seq[:, :1]), rest], 1)
        else:
            y = self.mixer(self.norm(seq), state)[0]
        b = self.last((seq + y)[:, [2 * a for a in at]])
        return self.answer(b, cue), b


def target(mode, d, take):
    return d["relation"][take] if mode == "direct" else -d["error"][take]


def choose(data, take, quality):
    return data["cue"][take], data["file"][take], data["message"][take, quality]


def batch(data, take, deck, span):
    return deck.pull(data["id"][take], data["t"][take], span)


@torch.no_grad()
def early(model, deck, data, keep):
    losses = []
    for idx in keep.split(48):
        x, state = batch(data, idx, deck, 8)
        y = target(model.mode, data, idx)
        for mode in (0, 1):
            pred, _ = model(x, state, *choose(data, idx, mode))
            losses.append((pred[:, -1] - y).square().sum(-1))
    return float(torch.cat(losses).mean().sqrt())


def train(world, deck, arm, seed, fit, stop, n=1600, smoke=False):
    torch.manual_seed(seed)
    model = Model(world, arm)
    group = [
        dict(params=model.write.parameters(), lr=0.002),
        dict(params=model.head.parameters(), lr=0.0012),
        dict(params=model.mixer.parameters(), lr=0.0012),
    ]
    opt = torch.optim.AdamW(group, weight_decay=0.01)
    lr = [k["lr"] for k in group]
    rng = torch.Generator().manual_seed(seed + 702)
    ck = None
    logs = []
    all_loss = []
    tic = time.monotonic()
    early_idx = torch.where(stop["kind"] == 0)[0]
    if smoke:
        early_idx = early_idx[:48]
    for step in range(n):
        order = torch.randint(len(fit["t"]), (BATCH,), generator=rng)
        choice = torch.randint(2, (BATCH,), generator=rng)
        x, state = batch(fit, order, deck, 8)
        cue, file, delta = choose(fit, order, choice)
        p, b = model(x, state, cue, file, delta)
        y = target(arm, fit, order)
        scale = 1.7 if arm == "direct" else 0.5
        error = (p - y[:, None]).square().sum(-1)
        loss = error.mean() / scale**2
        factor = min((step + 1) / 40, 0.1 + 0.9 * 0.5 * (math.cos(math.pi * step / n) + 1))
        for g, rate in zip(opt.param_groups, lr):
            g["lr"] = rate * factor
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        all_loss.append(float(error.detach()[:, -1].mean()))
        if step + 1 in (1, 40, 100, n) or (step + 1) % 200 == 0:
            score = early(model, deck, stop, early_idx)
            if ck is None or score < ck["best"]:
                ck = dict(best=score, step=step + 1, state=copy.deepcopy(model.state_dict()))
            logs.append(
                dict(
                    step=step + 1,
                    err=float(np.mean(all_loss[-100:]) ** 0.5),
                    early=score,
                    grad=float(grad),
                    sec=time.monotonic() - tic,
                )
            )
            print(
                arm,
                seed,
                step + 1,
                round(logs[-1]["err"], 3),
                round(score, 3),
                round(logs[-1]["sec"], 2),
                flush=True,
            )
    ck.update(trace=logs, arm=arm, seed=seed, steps=n)
    return ck


def fit(arms, seeds, smoke=False):
    TRIALS.mkdir(exist_ok=True)
    net, cfg, details = network(2)
    deck = Context(net.belief.mixers[-1], (*E.FIT, *E.EARLY))
    if not (DECK / "cues.pt").exists():
        seal_cues()
    for seed in seeds:
        trainset = assemble(E.FIT[:1] if smoke else E.FIT, "mixed", seed)
        stop = assemble(E.EARLY, "independent", seed)
        for arm in arms:
            dst = TRIALS / f"{arm}-{seed}.pt"
            if dst.exists() and not smoke:
                continue
            ck = train(net.belief, deck, arm, seed, trainset, stop, 40 if smoke else 1600, smoke)
            ck.update(source=details["model"], formula=sha(Path(__file__)))
            if not smoke:
                torch.save(ck, dst.with_suffix(".part"))
                dst.with_suffix(".part").replace(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arms", nargs="+", choices=["conditional", "direct", "common"])
    p.add_argument("--seed", type=int, choices=E.SEEDS, nargs="+", default=E.SEEDS)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    fit(args.arms, args.seed, args.smoke)
