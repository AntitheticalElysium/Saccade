"""Frozen held-out predictions and interchange tests. Labels never enter access.forward."""

import torch
import numpy as np
from access import ARMS, SEEDS, N, ROOT, dataset, get, load_features
from cases import groupmeta, synthetic, natural, no_update, apply, reorder, reversal


def mse(a, b):
    return (a - b).square().mean(-1)


def better(out, truth, lure):
    return (mse(out, truth) < mse(out, lure)).float()


def nearest(out, target):
    d = (out[:, :, None] - target[:, None]).square().mean(-1)
    is_min = d.diagonal(dim1=1, dim2=2) <= d.amin(-1)
    return (is_min & ((d == d.amin(-1, keepdim=True)).sum(-1) == 1)).float()


def exchange_index(net, mem, perm):
    # Swap the earlier antecedents for forming later contextual keys only.
    alt = mem[0].clone()
    alt[:, :, 0] = reorder(alt[:, :, 0], perm)
    tmp = []
    hook = net.hist.register_forward_hook(lambda m, i, v: tmp.append(v))
    apply(net, (alt, mem[1], mem[2]), alt[:, :, 0])
    hook.remove()
    before = torch.arange(3 * N, device=alt.device) % 3 == 0

    def modify(layer, i, v):
        return torch.where(before[None, :, None], v, tmp[0])

    return net.hist.register_forward_hook(modify)


def paired_arrays(n, dev):
    return [
        torch.tensor(i, device=dev)[None].expand(n, -1)
        for i in [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2]]
    ]


def na(net, mem, x):
    # The only input to the query is its measured cue and request horizon / period.
    a, b, c, u = x[:, :, 6], x[:, :, 2], x[:, :, 3], x[:, :, 7]
    y, w, w1, w2, _ = apply(net, mem, a, return_info=True)
    A = apply(net, mem, a, 0)
    B = apply(net, mem, b, 0)
    H = apply(net, mem, b, 2)
    one = apply(net, no_update(mem), a)
    # Remove just the relevant entries. All four cues are still presented individually.
    eye = torch.eye(N, device=x.device, dtype=torch.bool)[None, :, :, None]
    miss = eye.expand(len(a), N, N, 3).flatten(2)
    lost, sw, *_ = apply(net, mem, a, deny_first=miss, deny_second=miss, return_info=True)
    return dict(
        nat_mse=mse(y, u),
        nat_near=nearest(y, u),
        nat_empty_mse=mse(0 * y, u),
        nat_removed=mse(lost, u),
        nat_null=1 - w.sum(2),
        nat_null_missing=1 - sw.sum(2),
        nat_old_mse=mse(one, u),
        direct_a=nearest(A, x[:, :, 1]),
        direct_b=nearest(B, x[:, :, 5]),
        old_b=nearest(H, c),
        nat_ab_mass=w1[:, :, 0::3].diagonal(dim1=1, dim2=2),
        nat_bc_mass=(w2[:, :, 1::3] + w2[:, :, 2::3]).diagonal(dim1=1, dim2=2),
    )


def controlled(net, x):
    n = len(x)
    dev = x.device
    base, swap, unrelated, pair = paired_arrays(n, dev)
    a, b, c = x[:, :, 6], x[:, :, 2], x[:, :, 3]
    vals = {}

    def note(k, z):
        vals.setdefault(k, []).append(z.float())

    # A complete 2x2 crossing. Reversing either mapping alone reverses the desired result.
    mask = torch.eye(N, device=dev, dtype=torch.bool)[None].expand(n, -1, -1)
    early = (torch.arange(3 * N, device=dev) % 3 == 0)[None, None, :]
    deny = mask.repeat_interleave(3, dim=2)
    left_deny = deny & early
    right_deny = deny & ~early
    orig = synthetic(x, base)
    # Raw features and second lookup remain available when first result is cut.
    y, w, w1, w2, _ = apply(net, orig, a, return_info=True)
    order = torch.arange(3 * N - 1, -1, -1, device=dev)[None].expand(n, -1)
    torch.testing.assert_close(y, apply(net, orig, a, order=order), rtol=1e-4, atol=2e-5)
    for label, kwargs in [
        ("intact", {}),
        ("blocked_key", {"cut_keys": True}),
        ("parallel", {"cut_refine": True}),
        ("cut_both", {"cut_keys": True, "cut_refine": True}),
        ("no_ab_first", {"deny_first": left_deny}),
        ("no_bc_second", {"deny_second": right_deny}),
        ("no_irrel_first", {"deny_first": left_deny.roll(2, 1)}),
        ("no_irrel_second", {"deny_second": right_deny.roll(2, 1)}),
    ]:
        y1 = apply(net, orig, a, **kwargs)
        if (label == "blocked_key" and not net.bind) or (label == "parallel" and not net.feedback):
            torch.testing.assert_close(y1, y, atol=0, rtol=0)
        note("path_" + label, nearest(y1, c))
        note("loss_" + label, mse(y1, c))
        if label in ["intact", "cut_both"]:
            note("ab_" + label, nearest(apply(net, orig, a, 0, **kwargs), x[:, :, 1]))
            note("bc_" + label, nearest(apply(net, orig, b, 0, **kwargs), c))
    for tag, perm in [("related", swap), ("irrelevant", unrelated)]:
        # Intervene on the derived contextual addresses only. No raw row is swapped.
        hook = exchange_index(net, orig, perm)
        k = apply(net, orig, a)
        hook.remove()
        if not net.bind:
            torch.testing.assert_close(k, y, rtol=0, atol=1e-5)
        note("key_" + tag, nearest(k, c))
        note("key_choice_" + tag, better(k, c, reorder(c, pair)))
        # Substitute the first retrieval between prompts strictly inside the path to query 2.
        hook = net.refine.register_forward_pre_hook(
            lambda _, args: (reorder(args[0], perm),) if net.feedback else args
        )
        k = apply(net, orig, a)
        hook.remove()
        if not net.feedback:
            torch.testing.assert_close(k, y, rtol=0, atol=1e-5)
        note("refine_" + tag, nearest(k, c))
        note("refine_choice_" + tag, better(k, c, reorder(c, pair)))
    note("intact_choice", better(y, c, reorder(c, pair)))
    xa = []
    for ep in (base, pair):
        for lp in (base, pair):
            # Correct answer changes if and only if one leg is reversed.
            branch = synthetic(x, lp, early_perm=ep)
            t = lp.gather(1, ep)
            pred = apply(net, branch, a)
            wanted = reorder(c, t)
            xa.append(better(pred, wanted, reorder(wanted, pair)))
    note("cross_all", torch.stack(xa).prod(0))
    note("cross_mean", torch.stack(xa).mean(0))
    # Two equally frequent old/new orientations. The other two answers never change.
    for p, r in [(base, swap), (swap, base)]:
        before = synthetic(x, p)
        after = synthetic(x, p, r)
        old, now = reorder(c, p), reorder(c, r)
        oldguess = apply(net, before, a)
        newguess = apply(net, after, a)
        oldagain = apply(net, after, a, 3)
        directbefore = apply(net, before, b, 0)
        directnow = apply(net, after, b, 0)
        directthen = apply(net, after, b, 2)
        directA = apply(net, after, a, 0)
        success = better(oldguess, old, reorder(old, pair))
        update = better(newguess, now, reorder(now, pair))
        retained = better(oldagain, old, reorder(old, pair))
        Bnew = better(directnow, now, reorder(now, pair))
        Bpast = better(directthen, old, reorder(old, pair))
        Bb = better(directbefore, old, reorder(old, pair))
        note("pre", success)
        note("post", update)
        note("both", success * update)
        note("retro", retained)
        note("pre_post_retro", success * update * retained)
        note("pre_four", nearest(oldguess, old))
        note("post_four", nearest(newguess, now))
        note("old_four", nearest(oldagain, old))
        note("retain_A", nearest(directA, x[:, :, 1]))
        note("direct_new", Bnew)
        note("direct_old", Bpast)
        note("direct_both", Bnew * Bpast * Bb)
        note("all_required", success * update * retained * Bnew * Bpast * Bb * nearest(directA, x[:, :, 1]))
        note("post_gap", mse(newguess, reorder(now, pair)) - mse(newguess, now))
        # Third cue had the same initial right outcome as first. Revalue only the first two.
        m = tuple(z.clone() for z in after)
        m[1][:, 2, 1:3] = old[:, 0, None]
        ydup = apply(net, m, a)
        note("duplicate", better(ydup[:, 2], old[:, 0], old[:, 1]))
        note(
            "duplicate_joint",
            better(ydup[:, 2], old[:, 0], old[:, 1]) * better(ydup[:, 0], old[:, 1], old[:, 0]),
        )
    out = {k: torch.stack(v).mean(0) for k, v in vals.items()}
    out["balanced_both"] = torch.stack(vals["both"]).prod(0)
    return out


@torch.no_grad()
def run():
    torch.set_num_threads(3)
    data = dataset("test")
    groups = groupmeta(data)
    feat, up = load_features(data, "cpu")
    real, mask = reversal(data)
    selected = np.nonzero(real)[0]
    world = data["world"]
    trials = []
    # Retain every naturally changed row. Sample different worlds in the same stratum as distractors.
    rng = np.random.default_rng(9916)
    for j in selected:
        pool = np.unique(world[data["group"] == data["group"][j]])
        others = rng.choice(pool[pool != world[j]], 3, replace=False)
        trials.append([j] + [rng.choice(np.nonzero(world == v)[0]) for v in others])
    trials = np.array(trials)
    np.savez_compressed(ROOT / "real_cases.npz", ix=trials, world=world[selected])
    all_scores = []
    for arm in ARMS:
        for seed in SEEDS:
            net = get(arm, seed, "cpu")
            stats = {}
            for jj in torch.from_numpy(groups.reshape(-1, 4)).split(256):
                x = feat[jj].float()
                m = natural(x, up[jj])
                scores = na(net, m, x) | controlled(net, x)
                for k, v in scores.items():
                    stats.setdefault(k, []).append(v.cpu().numpy())
            result = {k: np.concatenate(v).reshape(*groups.shape[:2], -1) for k, v in stats.items()}
            x = feat[trials].float()
            m = natural(x, up[trials])
            ask = x[:, :, 6]
            curr = apply(net, m, ask)[:, 0].reshape(-1, 21, 16)
            then = apply(net, m, ask, 3)[:, 0].reshape(-1, 21, 16)
            early = apply(net, no_update(m), ask)[:, 0].reshape(-1, 21, 16)
            prev = x[:, 0, 3].reshape(-1, 21, 16)
            latest = x[:, 0, 5].reshape(-1, 21, 16)
            target = x[:, 0, 7].reshape(-1, 21, 16)
            where = torch.tensor(mask[selected])

            def avg(v):
                return ((v * where).sum(1) / where.sum(1)).numpy()

            for label, out in [("pre", early), ("post", curr), ("retro", then)]:
                result["real_" + label + "_new"] = avg(better(out, latest, prev))
                result["real_" + label + "_mse"] = avg(mse(out, target))
            result["real_joint"] = avg(
                better(early, prev, latest) * better(curr, latest, prev) * better(then, prev, latest)
            )
            result["real_both"] = avg(better(early, prev, latest) * better(curr, latest, prev))
            result["real_pre_old"] = avg(better(early, prev, latest))
            result["real_post_old"] = avg(better(curr, prev, latest))
            all_scores.append(result)
            print(arm, seed, "evaluated", len(result), flush=True)
    np.savez_compressed(
        ROOT / "predictions.npz",
        **{k: np.stack([z[k] for z in all_scores]).reshape(4, 3, *v.shape) for k, v in result.items()},
    )


if __name__ == "__main__":
    run()
