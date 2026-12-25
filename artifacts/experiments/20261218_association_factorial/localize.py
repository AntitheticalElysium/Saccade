"""Post hoc. No optimization, same fixed parameters and scenes, period-logit substitutions."""

from access import ROOT, ARMS, SEEDS, N, dataset, get, load_features
import torch
import numpy as np
import json
from cases import natural, synthetic, apply, no_update, reorder, reversal
from evaluate import mse, better, paired_arrays


def inventory(data):
    active = data["rows"][:, 2] != data["rows"][:, 3]
    grid = data["grid"].astype(int)

    def clear(z):
        return (z > 1) & (z < 32)

    old, late, target = grid[:, 3], grid[:, 5], grid[:, 7]
    both = clear(old) & clear(late) & active[:, None]
    new = both & (old != late)
    confirmed = new & (target == late)
    strict, _ = reversal(data)
    a = data["sensory"][:, [3, 5, 7]].astype(float)
    old_err = ((a[:, 0] - a[:, 2]) ** 2).mean(2)
    late_err = ((a[:, 1] - a[:, 2]) ** 2).mean(2)
    return dict(
        n=len(active),
        refreshed=int(active.sum()),
        both_clear=int(both.sum()),
        changed=int(new.sum()),
        confirmed=int(confirmed.sum()),
        changed_cases=int(new.any(1).sum()),
        confirmed_cases=int(confirmed.any(1).sum()),
        strict=int(strict.sum()),
        strict_worlds=len(np.unique(data["world"][strict])),
        loss_old=float(old_err[active].mean()),
        loss_late=float(late_err[active].mean()),
        old_closer=float((old_err[active].mean(1) < late_err[active].mean(1)).mean()),
        equal=float((old_err[active].mean(1) == late_err[active].mean(1)).mean()),
    )


def patch(net, name, orig):
    net.bias.copy_(orig)
    if name == "swap":
        net.bias[1, :, 1:] = orig[1, :, 1:].flip(1)
    if name == "direct":
        net.bias[1, :, 1:] = orig[0, :, 1:]


def newstats(net, x, ok):
    a, b, c = x[:, :, 6], x[:, :, 2], x[:, :, 3]
    base, swap, _, pair = paired_arrays(len(a), a.device)
    out = {}

    def add(k, y):
        out.setdefault(k, []).append(y)

    eq = torch.eye(N, device=x.device, dtype=torch.bool)[None].expand(len(a), -1, -1)
    deny = eq.repeat_interleave(3, 2) & ((torch.arange(12, device=x.device) % 3 == 1)[None, None, :])
    raw = net.bias.detach().clone()
    m = natural(x, ok)
    for name in ["orig", "swap", "direct"]:
        patch(net, name, raw)
        z = apply(net, m, a)
        add(name + "_real", mse(z, x[:, :, 7]))
        add(name + "_empty_history", mse(apply(net, no_update(m), a), x[:, :, 7]))
    patch(net, "orig", raw)
    for before, after in ((base, swap), (swap, base)):
        old = synthetic(x, before)
        new = synthetic(x, before, after)
        t0, t1 = reorder(c, before), reorder(c, after)
        direct, w, *_ = apply(net, new, b, 0, return_info=True)
        prior = apply(net, new, b, 2)
        direct_hit = better(direct, t1, reorder(t1, pair)) * better(prior, t0, reorder(t0, pair))
        add("direct_available", direct_hit)
        for v, label in [(w, "directlookup")]:
            for j in [1, 2]:
                add(label + str(j), v[:, :, j::3].diagonal(dim1=1, dim2=2))
        for name in ["orig", "swap", "direct", "delete"]:
            patch(net, name, raw)
            p0 = apply(net, old, a)
            # Deny only on the final access. All old rows still exist at encoding.
            kwargs = {"deny_second": deny} if name == "delete" else {}
            p1, v, *_ = apply(net, new, a, return_info=True, **kwargs)
            p2 = apply(net, new, a, 3, **kwargs)
            h = better(p0, t0, reorder(t0, pair))
            updated_hit = better(p1, t1, reorder(t1, pair))
            t = better(p2, t0, reorder(t0, pair))
            for k, val in [
                ("before", h),
                ("after", updated_hit),
                ("retro", t),
                ("joint", h * updated_hit),
                ("triple", h * updated_hit * t),
                ("direct_and_indirect", updated_hit * direct_hit),
            ]:
                add(name + "_" + k, val)
            for j in [1, 2]:
                add(name + "_mass" + str(j), v[:, :, j::3].diagonal(dim1=1, dim2=2))
        patch(net, "orig", raw)
    return {k: torch.stack(v).mean(0).cpu().numpy() for k, v in out.items()}


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    meta = dict(np.load(ROOT / "membership.npz"))
    d = dataset("test")
    info = {k: inventory(dataset(k)) for k in ["train", "valid"]}
    info["test"] = inventory(d)
    sel = meta["sets"]
    real = np.load(ROOT / "real_cases.npz")["ix"]
    where = torch.tensor(meta["change"][real[:, 0]])
    feat, update = load_features(d, "cpu")
    output = []
    for arm in ARMS:
        for seed in SEEDS:
            net = get(arm, seed, "cpu")
            raw = net.bias.detach().clone()
            scores = {}
            for u in torch.tensor(sel.reshape(-1, N)).split(256):
                m = newstats(net, feat[u].float(), update[u])
                for k, v in m.items():
                    scores.setdefault(k, []).append(v)
            final = {k: np.concatenate(v).reshape(sel.shape) for k, v in scores.items()}
            z = feat[real].float()
            a = z[:, :, 6]
            m = natural(z, update[real])
            old, late, target = [z[:, 0, i].reshape(-1, 21, 16) for i in (3, 5, 7)]
            for label in ["orig", "swap", "direct"]:
                patch(net, label, raw)
                p0 = apply(net, no_update(m), a)[:, 0].reshape_as(target)
                p1 = apply(net, m, a)[:, 0].reshape_as(target)
                p2 = apply(net, m, a, 3)[:, 0].reshape_as(target)
                pred = better(p1, late, old)
                for kind, y in dict(
                    post=pred,
                    both=pred * better(p0, old, late),
                    loss=mse(p1, target),
                    historical=better(p2, old, late),
                ).items():
                    final[label + "_changed_" + kind] = ((y * where).sum(1) / where.sum(1)).numpy()
            output.append(final)
            print(arm, seed, flush=True)
    (ROOT / "opportunity.json").write_text(json.dumps(info, indent=1) + "\n")
    np.savez_compressed(
        ROOT / "timing.npz",
        **{k: np.stack([z[k] for z in output]).reshape(4, 3, *v.shape) for k, v in output[0].items()},
    )


if __name__ == "__main__":
    main()
