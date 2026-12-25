"""Eight actions at once, with upstream AP1 inputs fixed at the choice. No revealed prefixes."""

from .common import C, archive, np, torch, dump, log, guard, save, OUT, measure
from .remote import input_set, Choice, SEEDS
from torch import nn
import torch.nn.functional as F
from copy import deepcopy
import sys


def inputs(dev):
    role = "dev" if dev else "train"
    d = input_set(role)
    path = C.S.LABELS / ("s0_" + role + "_labels.npz")
    with np.load(path) as f:
        length = f["ep_T"].astype(int)
        link = {(int(s), int(i)): n for n, (s, i) in enumerate(zip(f["ep_shard"], f["ep_slot"]))}
        eps = C.D.load_split(C.ckpt(10)["cfg"])[role]
        lab = np.array([link[(e.shard, e.slot)] for e in eps])
        e, t = d["query"][:, :2].numpy().T
        q = t[:, None] + np.arange(8)
        ids = lab[e]
        start = np.r_[0, length.cumsum()[:-1]]
        index = q + start[ids, None]
        avail = q < length[ids, None]
        index[~avail] = 0
        d["Y"] = torch.as_tensor(f["t_action"][index]).long()
        d["OK"] = torch.as_tensor(avail & ~f["t_exogenous"][index].astype(bool))
    assert (d["natural"] == d["Y"][:, 0]).all() and d["OK"][:, 0].all()
    return d


def train(tr, te, use, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = Choice("natural", use)
    net.out = nn.Linear(128, 8 * 17)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.002)
    ep = tr["query"][:, 0].unique()
    hold = ep[torch.randperm(len(ep), generator=torch.Generator().manual_seed(483))[: len(ep) // 6]]
    flag = torch.isin(tr["query"][:, 0], hold)
    train_idx = torch.where(~flag)[0]
    val = torch.where(flag)[0]

    def loss(i):
        mask = tr["OK"][i]
        return F.cross_entropy(net(tr, i).reshape(len(i), 8, 17)[mask], tr["Y"][i][mask])

    score = 1e6
    for j in range(22):
        net.train()
        for i in train_idx[torch.randperm(len(train_idx), generator=gen)].split(128):
            opt.zero_grad(set_to_none=True)
            loss(i).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
        net.eval()
        with torch.no_grad():
            q = sum(float(loss(i)) * int(tr["OK"][i].sum()) for i in val.split(128)) / int(
                tr["OK"][val].sum()
            )
        if q < score:
            best = j
            score = q
            state = deepcopy(net.state_dict())
        if j - best >= 4:
            break
    net.load_state_dict(state)

    def test(swap):
        with torch.no_grad():
            return (
                torch.cat([net(te, i, swap=swap) for i in torch.arange(len(te["Y"])).split(128)])
                .reshape(-1, 8, 17)
                .numpy()
            )

    a, b = test(False), test(True)
    if not use:
        np.testing.assert_array_equal(a, b)
    log(use, seed, best + 1, score)
    return dict(pred=a, swap=b, best=best + 1, val=score)


def report(te):
    y = te["Y"].numpy()
    mask = te["OK"].numpy()
    e = te["query"][:, 0].numpy()
    take = te["acted"].numpy()
    dur = np.array([0, 5, 5, 4, 4] + [0] * 12)[y[:, 0]]
    event = (np.arange(8) == dur[:, None] - 1) & take[:, None]
    march = ((np.arange(8)[None, :] >= dur[:, None] - 1) | ((y == y[:, 0, None]) & mask)).all(1)
    straight = event & march[:, None]
    groups = dict(
        all=mask,
        acted=take[:, None] & mask,
        before=(np.arange(8) < dur[:, None] - 1) & take[:, None] & mask,
        offered_last=event & mask,
        continued_last=straight & mask,
    )
    groups.update({f"lag{i + 1}": np.broadcast_to(np.arange(8) == i, mask.shape) & mask for i in range(8)})
    table = {}
    raw = dict(label=y, ok=mask, ep=e, query=te["query"].numpy())
    for name in ("true", "blind", "swapped"):
        z = np.stack(
            [
                archive(f"suffix_{int(name != 'blind')}_{seed}")["swap" if name == "swapped" else "pred"]
                for seed in SEEDS
            ]
        )
        logp = torch.tensor(z).log_softmax(-1).numpy()
        raw[name] = z
        err = -np.take_along_axis(logp, y[None, ..., None], -1)[..., 0]
        acc = z.argmax(-1) == y
        table[name] = dict(nll=err.mean(0), mode=acc.mean(0))
        log(name, [float(m[mask].mean()) for m in err])
    ans = {}
    for other in ["blind", "swapped"]:
        ans[other] = {
            k: {s: measure(e, v, field, table[other][k]) for s, field in groups.items()}
            for k, v in table["true"].items()
        }
        log(other, ans[other]["nll"]["all"], ans[other]["nll"]["continued_last"])
    dump("suffix", ans)
    save("suffix", **raw)


if __name__ == "__main__":
    guard()
    te = inputs(True)
    if "--report" not in sys.argv:
        tr = inputs(False)
        for use in [False, True]:
            for seed in SEEDS:
                key = f"suffix_{int(use)}_{seed}"
                if not (OUT / (key + ".npz")).exists():
                    save(key, **train(tr, te, use, seed))
        del tr
    report(te)
