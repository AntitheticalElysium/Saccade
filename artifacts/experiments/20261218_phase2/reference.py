"""Matched controls on the independent evidence. The previous ridge/age computation uses fixed observation values."""

from reader import torch, np, DEV, SLOT, CAL, ROOT

COEF = torch.load(
    ROOT.parent / "20261217_learned_place_read/run/coef.pt", map_location="cpu", weights_only=False
)["coef"].tolist()


@torch.no_grad()
def ridge(x, t):
    mem = x.model.denoiser.place
    z = x.z
    end = max(int(x.d["first"][t]), t - 4)
    rows = np.flatnonzero(z["scope"][:end] == z["scope"][t])
    if not len(rows):
        return torch.zeros(len(SLOT), 4, 16, device=DEV)
    # World-relative positions estimated from the anchored, integrated displacement sensor.
    earlier = z["position"][rows]
    unique, inv = np.unique(earlier, axis=0, return_inverse=True)
    inv = inv.flatten()
    times = np.zeros(len(unique), int)
    np.maximum.at(times, inv, rows)
    rel = unique - z["position"][t] + 63
    lut = np.load(ROOT / "calibration.npz")["src"]
    slot = lut[rel[:, 0], rel[:, 1]]
    sc = CAL[rel[:, 0], rel[:, 1]].astype(float)
    logits = COEF[0] * ((sc - mem.null) / (1 - mem.null)) + COEF[1] * np.log(t - times)[:, None]
    ok = slot >= 0
    logits[~ok] = -np.inf
    # As with all other arms: same address eligibility, no privileged exclusions.
    a = np.exp(logits - np.maximum(logits.max(0), -100))
    a = a / np.maximum(a.sum(0), 1e-12)
    ix = torch.tensor(rows, device=DEV)
    phase = mem.location.phase(torch.tensor(unique, device=DEV))
    K = torch.stack([mem.feature(j, phase) for j in range(4)]).double()
    phi = K[:, torch.tensor(inv, device=DEV)]
    w = x.strength[ix].T
    weighed = phi * w[:, :, None].double()
    gram = phi.transpose(1, 2) @ weighed
    gram.diagonal(dim1=-2, dim2=-1).add_(mem.lam)
    cov = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    V = x.val[ix].permute(2, 0, 1, 3).flatten(2).float()
    W0 = torch.stack([j.W2_0 for j in mem.stores])
    W = V.transpose(1, 2) @ (weighed @ cov).float() + W0 @ (cov * mem.lam).float()
    read = (K.float() @ W.transpose(1, 2)).reshape(4, len(unique), 82, 16)
    left, right = np.nonzero(ok)
    src = slot[left, right]
    out = torch.zeros(len(SLOT), 4, 16, device=DEV)
    coeff = torch.tensor(a[left, right], device=DEV, dtype=torch.float32)
    vals = read[:, left, src.astype(int)].transpose(0, 1) * coeff[:, None, None]
    perm = torch.tensor(np.argsort(right, kind="stable"), device=DEV)
    out = torch.segment_reduce(
        vals[perm],
        "sum",
        lengths=torch.tensor(np.bincount(right, minlength=len(SLOT)), device=DEV),
        initial=0.0,
    )
    return out


@torch.no_grad()
def static(f, key):
    x = f.x
    if key == "empty":
        return torch.zeros(f.size, 4, 16, device=DEV)
    if key == "ridge":
        return torch.cat([ridge(x, t) for t in f.rows])
    vals = x.val[f.evt, f.slot].float()
    if key == "mean":
        return (
            torch.segment_reduce(vals, "sum", lengths=f.count, initial=0.0)
            / f.count.clamp_min(1)[:, None, None]
        )
    if key == "latest":
        ix = f.count.cumsum(0) - 1
    elif key == "clear":
        # Privileged evidence gate for evaluation. Never inside the learned read.
        valid = torch.tensor(x.z["packed"], device=DEV)[f.evt, f.slot]
        rows = torch.arange(len(f.col), device=DEV).masked_fill((valid >= 32) | (valid < 2), -1)
        ix = torch.full((f.size,), -1, device=DEV, dtype=torch.long).scatter_reduce_(0, f.col, rows, "amax")
    else:
        raise ValueError(key)
    return vals[ix.clamp_min(0)].masked_fill((f.missing | (ix < 0))[:, None, None], 0)
