"""Independent CPU control. Apply native streaming prior and update across chunks on the matched packets."""

import torch
import numpy as np
import json
from encode import CK
import reader as R
import reference as B

R.DEV = B.DEV = torch.device("cpu")
torch.set_num_threads(1)


@torch.no_grad()
def check(x, t):
    m = x.model.denoiser.place
    end = max(int(x.d["first"][t]), int(t) - 4)
    ids = torch.where(torch.tensor(x.z["scope"][:end]) == 0)[0]
    poses = x.pos[ids]
    positions, inv = torch.unique(poses, dim=0, return_inverse=True)
    last = torch.full((len(positions),), -1).scatter_reduce_(0, inv, ids, "amax")
    loc = m.location
    now = loc.sightings(loc.phase(x.pos[t : t + 1]))
    keys = loc.sightings(loc.phase(positions))
    similarity, indices = (now @ keys.transpose(1, 2) / loc.W.shape[0]).max(-1)
    valid = similarity.double() > m.null
    # Independent lookup by the native keys at both absolute path-integrated poses.
    logit = (
        B.COEF[0] * (similarity.double() - m.null) / (1 - m.null)
        + B.COEF[1] * (t - last)[:, None].double().log()
    )
    weight = logit.masked_fill(~valid, -1e20).softmax(0) * valid
    aligned = x.slots[indices]
    ph = loc.phase(positions)
    zs = m.empty(1, 0, R.DEV)
    vals = []
    for j in range(4):
        st = {"P": zs["P"][:, j], "Wd": zs["Wd"][:, j], "uid": zs["uid"]}
        k = m.feature(j, ph)
        for index in range(0, len(ids), 128):
            y = slice(index, index + 128)
            step = ids[y]
            v = x.val[step, :, j].flatten(1).float()
            uid = torch.zeros((1, len(step) + 1), dtype=torch.long)
            flag = torch.ones_like(uid, dtype=torch.bool)
            q = torch.zeros(1, len(step) + 1, k.shape[-1])
            _, st, _ = m.solve(
                j,
                k[inv[y]][None],
                v[None],
                x.strength[step, j][None],
                flag[:, 1:],
                uid[:, 1:],
                uid,
                flag,
                st,
                q,
                len(step),
            )
        W = m.stores[j].W2_0 @ (m.lam * st["P"][0]).float() + st["Wd"][0]
        bank = (k @ W.T).unflatten(-1, (82, 16))
        retrieved = bank[torch.arange(len(k))[:, None], aligned]
        vals.append((retrieved * weight[..., None]).sum(0))
    observed = torch.stack(vals, 1)
    expected = B.ridge(x, int(t))
    error = (observed - expected).abs()
    rel = error.norm() / expected.norm()
    assert rel < 0.001
    return dict(
        world=x.world,
        t=int(t),
        sightings=len(ids),
        poses=len(positions),
        max_error=float(error.max()),
        relative=float(rel),
    )


if __name__ == "__main__":
    ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
    model = R.M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.eval().requires_grad_(False)
    rows = []
    for world in [96, 117]:
        x = R.device(R.data(world))
        x.model = model
        steps = np.where(x.allowed.any(1))[0]
        for t in steps[[len(steps) // 8, len(steps) // 2, -1]]:
            rows.append(check(x, t))
            print(rows[-1])
    (R.ROOT / "bank_check.json").write_text(json.dumps(rows, indent=2) + "\n")
