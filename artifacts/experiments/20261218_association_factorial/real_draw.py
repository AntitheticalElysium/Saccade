"""Same physical sampler on all naturally changed anchors. Only the first cue is scored in each set."""

import torch
import numpy as np
import time
from physical import capture, initial, readout, CK, C, M, DEV, PASSES, combine
from cases import natural, no_update, apply, reversal
from access import ROOT, get, ARMS, SEEDS, dataset


@torch.no_grad()
def main():
    tic = time.monotonic()
    torch.cuda.set_per_process_memory_fraction(0.52)
    ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
    model = M.M0(ck["cfg"]).eval().to(DEV)
    model.load_state_dict(ck["model"])
    probe = C.reader(DEV)
    d = dataset("test")
    idx = np.load(ROOT / "real_cases.npz")["ix"]
    selected = idx[:, 0]
    match, area = reversal(d)
    assert np.array_equal(np.flatnonzero(match), selected)
    assert len(idx) % 4 == 0
    assert np.all(np.diff(d["group"][idx].ravel()) >= 0)
    slots = d["slots"][selected, 7].reshape(-1, 4, 21)
    f = torch.tensor(d["sensory"][idx], device=DEV).flatten(-2).float()
    a = f[:, :, 6]
    obs = torch.tensor(d["rows"][idx, 3] > d["rows"][idx, 2], device=DEV)
    mem = natural(f, obs)
    x = capture(model, idx.ravel(), d)
    crop = torch.tensor(area[selected], device=DEV)
    truth = torch.tensor(d["grid"][selected, 7], device=DEV)
    old = torch.tensor(d["grid"][selected, 3], device=DEV)
    assert ((truth != old) | ~crop).all()
    B = len(selected) * PASSES
    g = torch.Generator(device=DEV).manual_seed(3666632)
    p = torch.randn(B, 1, 81, 16, generator=g, device=DEV)
    v = torch.randn(B, 1, 8, generator=g, device=DEV)
    out = dict(ix=selected, mask=crop.cpu().numpy(), new=truth.cpu().numpy(), old=old.cpu().numpy())

    def run(tag, z):
        y = readout(model, probe, z.reshape(-1, 4, 21, 4, 16), slots, p, v).reshape(len(idx), PASSES, 21, 17)
        out[tag + "_pred"] = y[..., 16].cpu().numpy().astype(np.int8)
        out[tag + "_loss"] = ((y[..., :16] - f[:, 0, 7].reshape(-1, 1, 21, 16)) ** 2).mean(-1).cpu().numpy()

    prior = torch.stack([b[0, 0].view(82, 16) for b in initial(model, 1)[0].values], 1)
    run("empty", prior[torch.tensor(slots, device=DEV)])
    run("supplied_old", x[:, 0, 1])
    run("supplied_new", x[:, 0, 2])
    print("real controls", len(idx), round(time.monotonic() - tic, 1), flush=True)
    for arm in ARMS:
        for seed in SEEDS:
            net = get(arm, seed, DEV)
            bias = net.bias.clone()
            for label, m, req in [
                ("before", no_update(mem), 1),
                ("now", mem, 1),
                ("past", mem, 3),
                ("direct_bias", mem, 1),
            ]:
                if label == "direct_bias":
                    net.bias[1, :, 1:] = bias[0, :, 1:]
                w = apply(net, m, a, req, return_info=True)[1]
                run(f"{arm}_{seed}_{label}", combine(w, x)[:, 0])
            print(
                arm,
                seed,
                round(time.monotonic() - tic, 1),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
    np.savez_compressed(ROOT / "actual_draws.npz", **out)


if __name__ == "__main__":
    main()
