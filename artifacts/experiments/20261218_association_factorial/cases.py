"""Real, test-only, and matched cases. Correct row indices are used only by interventions and evaluators."""

import numpy as np
import torch
from access import N, ROOT, dataset, rows


def group(data):
    gen = np.random.default_rng(812019)
    bags = []
    for i in range(3, 7):
        worlds = np.unique(data["world"][data["group"] == i])
        for four in gen.permutation(worlds)[: len(worlds) // N * N].reshape(-1, N):
            units = []
            for e in four:
                j = np.where(data["world"] == e)[0]
                indices = gen.permutation(j)
                if len(indices) < 32:
                    indices = np.r_[indices, gen.choice(j, 32 - len(indices))]
                units.append(indices[:32])
            bags.append(np.stack(units, 1))
    z = np.stack(bags)
    assert len(np.unique(data["world"][z])) == len(z) * N
    assert (data["world"][z] == data["world"][z[:, 0]][:, None, :]).all()
    return z


def reversal(data):
    m = data["grid"]
    clean = (m > 1) & (m < 32)
    eq = (m[:, 2] == m[:, 4]).all(1)
    sub = clean[:, 3] & clean[:, 5] & clean[:, 7] & (m[:, 3] != m[:, 5]) & (m[:, 5] == m[:, 7])
    active = data["rows"][:, 3] != data["rows"][:, 2]
    narrow = active & eq & clean[:, 2].all(1) & sub.any(1)
    return narrow, sub


def natural(x, visible):
    return rows(x, visible)


def no_update(mem):
    a, b, t = mem
    flags = t.clone()
    flags[:, :, 2] = False
    return a, b, flags


def reorder(x, p):
    return x.gather(1, p[..., None].expand(-1, -1, x.shape[-1]))


def synthetic(x, pre_perm, post_perm=None, early_perm=None):
    # Independently change the endpoints of the actual episodes without changing the observed cue.
    a, b, c, d = x[:, :, 0], x[:, :, 1], x[:, :, 2], x[:, :, 3]
    left = torch.stack([a, c, c], 2)
    if early_perm is not None:
        b = reorder(b, early_perm)
    right = torch.stack(
        [b, reorder(d, pre_perm), reorder(d, pre_perm if post_perm is None else post_perm)], 2
    )
    visible = torch.ones_like(left[:, :, :, 0], dtype=torch.bool)
    if post_perm is None:
        visible[:, :, 2] = False
    return left, right, visible


def apply(m, mem, query, horizon=1, **args):
    req = torch.full(query.shape[:2], horizon, device=query.device, dtype=torch.long)
    return m(mem, query, req, **args)


def groupmeta(data):
    sets = group(data)
    narrow, change = reversal(data)
    rows0 = data["rows"]
    assert ((rows0[:, 4] - rows0[:, 3]) > 8).all()
    print(
        "test",
        len(rows0),
        len(set(data["world"])),
        len(sets),
        len(set(sets.flatten())),
        int(narrow.sum()),
        len(set(data["world"][narrow])),
    )
    np.savez_compressed(
        ROOT / "membership.npz", world=data["world"], rows=rows0, sets=sets, narrow=narrow, change=change
    )
    return sets


if __name__ == "__main__":
    data = dataset("test")
    groupmeta(data)
