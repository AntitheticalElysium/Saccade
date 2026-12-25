"""Cross-fitted provisional motor policy, then a shared refinement pass over the selected crop."""

from tape import RUN, SEEDS, raw, sites, load, guard, save
import torch, numpy as np, time, gc
from torch import nn
from torch.nn import functional as F
from tokens import Stream


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.before = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 48))
        self.after = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 48))
        self.body = Stream()
        self.decide = nn.Sequential(nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 8 * 17))

    def initial(self, kv, bp):
        return self.body(kv, seed=self.before(bp))

    def update(self, intent, focus, bc):
        return self.body(focus, seed=intent + self.after(bc))

    def logits(self, state):
        return self.decide(state).reshape(-1, 8, 17)


def loss(logits, a, ok):
    y = F.cross_entropy(logits.transpose(1, 2), a, reduction="none")
    return ((y * ok).sum(0) / ok.sum(0).clamp_min(1)).sum()


@torch.no_grad()
def predict(model, kv, bp, ask):
    res = []
    for ix in ask.split(48):
        z = model.initial(kv[ix], bp[ix])
        res.append(model.logits(z)[:, 0].softmax(-1))
    return torch.cat(res)


def permutation(e):
    idx = np.argsort(e, kind="stable")
    p = np.empty(len(e), int)
    p[idx] = np.roll(idx, len(idx) // 2)
    assert (e[p] != e).all() and len(set(p)) == len(e)
    return p


def train(seed):
    train = sites("train")
    test = sites("dev")
    prof = np.load(RUN / "train_motor.npz")
    ok = torch.from_numpy(prof["valid"])
    act = torch.from_numpy(prof["act"])
    p = torch.from_numpy(load("train", "kv"))
    f = torch.from_numpy(load("train", "fine"))
    bp = torch.from_numpy(raw("train", "pre")).float()
    bc = torch.from_numpy(raw("train", "post")).float()
    g = np.random.default_rng(499122)
    eps = g.permutation(np.unique(train[:, 0]))
    fold = np.isin(train[:, 0], eps[: len(eps) // 2]).astype(int)
    assert len(eps) == 1800
    known = torch.zeros(len(train), 17)
    tic = time.monotonic()
    info = []
    completed = []
    for part in range(2):
        guard()
        teach = torch.tensor(np.where(fold != part)[0])
        ask = torch.tensor(np.where(fold == part)[0])
        assert not set(train[teach, 0]) & set(train[ask, 0])
        torch.manual_seed(771843 + seed + part)
        net = Policy()
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.05)
        step = 0
        stats = []
        for epoch in range(10):
            guard()
            num = []
            net.train()
            for b in teach[torch.randperm(len(teach))].split(64):
                opt.zero_grad(set_to_none=True)
                step += 1
                opt.param_groups[0]["lr"] = 0.001 * min(1, step / 30)
                before = net.initial(p[b], bp[b])
                corrected = net.update(before, f[b], bc[b])
                y0 = loss(net.logits(before), act[b], ok[b])
                y1 = loss(net.logits(corrected), act[b], ok[b])
                objective = 0.5 * (y0 + y1)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                num.append([float(y0.detach()), float(y1.detach())])
            stats.append(np.mean(num, axis=0).tolist())
            if epoch in (0, 4, 9):
                print(seed, part, epoch, stats[-1], round(time.monotonic() - tic, 1), flush=True)
        net.eval()
        torch.save(net.state_dict(), RUN / f"motor{seed}_{part}.pt")
        known[ask] = predict(net, p, bp, ask)
        info.append(dict(part=part, train=len(teach), out_of_fold=len(ask), loss=stats))
        completed.append(net)
        del net, opt
    del p, f
    gc.collect()
    guard()
    ep = torch.from_numpy(load("dev", "kv"))
    eb = torch.from_numpy(raw("dev", "pre")).float()
    dev = torch.stack([predict(net, ep, eb, torch.arange(len(test))) for net in completed]).mean(0)
    for z in (known, dev):
        assert torch.isfinite(z).all()
        torch.testing.assert_close(z.sum(1), torch.ones(len(z)))
    a = torch.tensor(test[:, 5])
    y = -dev[torch.arange(len(test)), a].log()
    use = (test[:, 4] > 0) & (test[:, 2] & 1 != 0)
    params = sum(v.numel() for v in completed[0].parameters())
    save(
        f"motor_{seed}",
        dict(
            seconds=time.monotonic() - tic,
            parts=info,
            parameters=params,
            pre_loss=float(y[use].mean()),
            pre_acc=float((dev.argmax(-1)[use] == a[use]).float().mean()),
        ),
    )
    path = RUN / f"intent{seed}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        train=known,
        dev=dev,
        fold=fold,
        train_perm=permutation(train[:, 0]),
        dev_perm=permutation(test[:, 0]),
    )
    tmp.replace(path)
    print("complete", seed, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for seed in SEEDS:
        if not (RUN / f"intent{seed}.npz").exists():
            train(seed)
        gc.collect()
