"""Controlled transfer into the actual four-store AP1 physical sampler. Never enters a factual history."""

from importlib import import_module
import time
import sys
import torch
import numpy as np
from access import ROOT, RUN, SEEDS, ARMS, get, dataset
from cases import group, natural, apply, synthetic
from evaluate import paired_arrays
from features import CK
from saccade import model as M, train as T
from saccade.eval import ap1_replay as RR

D = import_module("artifacts.experiments.20261217_phase1_evidence.draw")
C = import_module("artifacts.experiments.20261217_phase1_evidence.common")
DEV = torch.device("cuda")
PASSES = 2


def initial(m, batch):
    cmd = torch.full((batch, 1), -1, device=DEV, dtype=torch.long)
    bp = torch.zeros(batch, 1, m.cfg["belief"]["width"], device=DEV)
    rec = m.record.zero(batch, DEV)[:, None]
    fix = torch.full((batch, 1, 2), 4, device=DEV)
    pos = torch.zeros_like(fix)
    bank = RR.initial_bank(m, pos, torch.zeros_like(cmd), torch.ones_like(cmd), fix)
    return bank, cmd, bp, rec, fix, pos


def capture(m, idx, d):
    snapshots = []
    for i in range(3, 7):
        b = np.flatnonzero(d["group"][idx] == i)
        frames = np.load(RUN / f"obs{i}.npz")["frames"]
        # Exactly one CPU/GPU image per source encounter. Never load the query or subsequent target here.
        io = d["indices"][idx[b]][:, [0, 2, 4]].ravel()
        assert not np.any(d["indices"][idx[b], 7, None] == io.reshape(-1, 3))
        pos = d["slots"][idx[b]][:, [1, 3, 5]].reshape(-1, 21)
        out = []
        for lo in range(0, len(io), 32):
            sel = io[lo : lo + 32]
            # Padding keeps evaluation arithmetic comparable.
            grid = torch.tensor(frames[np.resize(sel, 32)], device=DEV)
            bank, cmd, bp, rec, fix, origin = initial(m, 32)
            x = m.perception(grid[:, None], fix)
            with T.autocast(DEV, m.cfg):
                M.context_pass(
                    m.denoiser,
                    x.parts(),
                    cmd,
                    (m.belief.memory(bp), rec),
                    fix,
                    m.denoiser.new_cache(),
                    m.cfg,
                    gen=torch.Generator(device=DEV).manual_seed(i * 77389 + lo),
                    place=bank,
                    pos=origin,
                )
            z = torch.stack([row[1][:, 0].view(32, 82, 16) for row in bank.pending[0][0]], 2)
            jj = torch.tensor(pos[lo : lo + len(sel)], device=DEV)
            out.append(z[torch.arange(len(sel), device=DEV)[:, None], jj])
        snapshots.append(torch.cat(out))
        del frames
    return torch.cat(snapshots).reshape(-1, 4, 3, 21, 4, 16)


def readout(m, probe, value, slots, p0, v0):
    # Value [ngroup, ncontext, 21, four, width]. Inputs to all other locations remain empty.
    n = value.shape[0] * 4
    j = torch.tensor(slots, device=DEV, dtype=torch.long).reshape(n, 21)
    value = value.reshape(n, 21, 4, 16)
    result = []
    for s in range(0, n * PASSES, 64):
        ids = torch.arange(s, min(s + 64, n * PASSES), device=DEV)
        rows = ids // PASSES
        bank, cmd, bp, rec, fix, origin = initial(m, len(ids))
        memory = torch.stack([a[:, 0].view(len(ids), 82, 16) for a in bank.values], 2)
        if value is not None:
            memory[torch.arange(len(ids), device=DEV)[:, None], j[rows]] = value[rows]
        ctx = dict(bp=bp, rec=rec, pos=origin, cmd=cmd)
        with T.autocast(DEV, m.cfg):
            px, lum = D.draw(
                m,
                m.denoiser.new_cache(),
                ctx,
                memory.permute(0, 2, 1, 3).contiguous(),
                p0[ids],
                v0[ids],
                torch.zeros_like(ids, dtype=torch.bool),
                False,
            )[0]
        pc = px[torch.arange(len(ids), device=DEV)[:, None], j[rows]]
        h = probe(torch.cat([pc, lum[:, None].expand(-1, 21, -1)], -1).half())["terr"].argmax(-1)
        result.append(torch.cat([pc, h[..., None]], -1))
    return torch.cat(result).reshape(-1, 4, PASSES, 21, 17)


def combine(w, x):
    return (w @ x.reshape(x.size(0), 12, -1)).reshape(-1, 4, 21, 4, 16)


def score_draw(draw, ref, truth, c, d):
    p = draw[..., :16]
    ref = ref.reshape(-1, 4, 1, 21, 16)
    mse = (p - ref).square().mean((-1, -2))
    right = draw[..., 16] == truth[:, :, None]
    dis = (p - c.reshape(-1, 4, 1, 21, 16)).square().mean((-1, -2)) - (
        p - d.reshape(-1, 4, 1, 21, 16)
    ).square().mean((-1, -2))
    mask = (truth > 1) & (truth < 32)
    return dict(
        mse=mse.cpu().numpy(),
        hit=(right & mask[:, :, None]).sum(-1).cpu().numpy(),
        advantage=dis.cpu().numpy(),
    )


@torch.no_grad()
def main(smoke):
    torch.cuda.set_per_process_memory_fraction(0.55)
    torch.manual_seed(3081)
    ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
    m = M.M0(ck["cfg"]).to(DEV).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    probe = C.reader(DEV)
    data = dataset("test")
    idx = group(data)[:, 0]
    if smoke:
        idx = idx[::32]
    tic = time.monotonic()
    x = torch.tensor(data["sensory"][idx], device=DEV).flatten(-2).float()
    allowed = torch.tensor(data["rows"][idx, 3] > data["rows"][idx, 2], device=DEV)
    slots = data["slots"][idx, 7]
    c = x[:, :, 3]
    d = c[:, [1, 0, 3, 2]]
    a = x[:, :, 6]
    truth = torch.tensor(data["grid"][idx, 7], device=DEV)
    v = capture(m, idx.reshape(-1), data)
    assert torch.isfinite(v).all()
    batch = len(idx) * 4 * PASSES
    gen = torch.Generator(device=DEV).manual_seed(1991833)
    p0 = torch.randn(batch, 1, 81, 16, generator=gen, device=DEV)
    v0 = torch.randn(batch, 1, 8, generator=gen, device=DEV)
    print("captured", v.shape, round(time.monotonic() - tic, 2), flush=True)
    saved = {"ix": idx, "den": ((truth > 1) & (truth < 32)).sum(2).cpu().numpy()}

    def case(tag, inp):
        out = readout(m, probe, inp, slots, p0, v0)
        for k, val in score_draw(out, x[:, :, 7], truth, c, d).items():
            saved[tag + "_" + k] = val
        return out

    # The learned map's empty read for all cells at the reset pose.
    blank = initial(m, 1)[0]
    prior = torch.stack([u[0, 0].view(82, 16) for u in blank.values], 1)[torch.tensor(slots, device=DEV)]
    empty = case("empty", prior)
    check = case("repeat", prior)
    torch.testing.assert_close(check, empty, rtol=0, atol=0)
    case("supplied", v[:, :, 2])
    case("early", v[:, :, 1])
    case("wrong", v[:, [1, 0, 3, 2], 1])
    ident, swap, _, both = paired_arrays(len(idx), DEV)
    order = torch.rand((len(idx), 12), generator=gen, device=DEV).argsort(1)
    p = natural(x, allowed)
    pre = synthetic(x, ident)
    post = synthetic(x, ident, both)
    updated = torch.stack([v[:, :, 0], v[:, :, 1], v[:, [1, 0, 3, 2], 1]], 2)
    for arm in ARMS:
        for seed in SEEDS:
            model = get(arm, seed, DEV)
            for label, mem, vals in [("natural", p, v), ("pre", pre, v), ("new", post, updated)]:
                y, w, *_ = apply(model, mem, a, order=order, return_info=True)
                torch.testing.assert_close(w @ mem[1].flatten(1, 2), y)
                case(f"{arm}_{seed}_{label}", combine(w, vals))
            print(
                arm,
                seed,
                round(time.monotonic() - tic, 2),
                round(torch.cuda.max_memory_allocated() / 2**20, 1),
                flush=True,
            )
            if smoke:
                return
    np.savez_compressed(ROOT / "physical.npz", **saved)


if __name__ == "__main__":
    main("--smoke" in sys.argv)
