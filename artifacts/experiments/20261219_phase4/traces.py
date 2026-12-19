"""Prepare the factual transition evidence on precisely the tapes of the dense gaze trial."""

from fresh import P, RUN, gpu_check
import numpy as np
import torch
from torch.nn import functional as F
import time
from saccade import model as M, data as D, chooser as C

OLD = P / "20261217_active_recollection" / "run"
AP = P.parent / "saccade_ap1" / "p1_world1"


def features(h, p, sharp, v, fix):
    pix = M.Percept(p, sharp, v, fix)
    cells = M.window(fix)
    fused = h.spatial_fusion(pix, cells)
    canvas = fused.new_zeros(len(p), 81, 64).scatter(1, cells[..., None].expand(-1, -1, 64), fused)
    mask = fused.new_zeros(len(p), 81).scatter(1, cells, 1.0)
    s = h.percept_in(torch.cat([p.flatten(1), canvas.flatten(1), mask, v], 1))
    return torch.cat(
        [s.float(), sharp.flatten(1).float(), F.one_hot((fix[:, 0] - 1) * 7 + fix[:, 1] - 1, 49), v.float()], 1
    )


def roll(m, eps, off, tape, rows, role):
    owners = np.unique(rows[:, 0])
    lengths = np.array([rows[rows[:, 0] == e, 1].max() + 1 for e in owners])
    start = np.r_[0, lengths.cumsum()[:-1]]
    count = int(lengths.sum())
    site = np.searchsorted(owners, rows[:, 0])
    meta = {k: [] for k in ["action", "outcome", "pos", "fix"]}
    tmp = RUN / f"ev_{role}_tmp.npy"
    ev = np.lib.format.open_memmap(tmp, "w+", dtype="float16", shape=(count, 889))
    for lo in range(0, len(owners), 16):
        if lo % 192 == 0:
            gpu_check()
        frames = []
        fixes = []
        for i in range(lo, min(lo + 16, len(owners))):
            e = owners[i]
            ep = eps[e]
            n = lengths[i]
            assert n <= ep.T
            a = D.episode_fields(ep)
            f = D.frames_of(ep, 0, n - 1)
            l = tape[off[e] : off[e] + n]
            assert (l >= 1).all() and (l <= 7).all()
            frames.append(f)
            fixes.append(l)
            meta["fix"].append(l)
            meta["action"].append(np.asarray(a["actions_taken"][:n]))
            meta["outcome"].append(np.stack([np.asarray(a["rewards"][:n]), np.asarray(a["terminated"][:n])], 1))
            meta["pos"].append(D.position(m.cfg["memory"]["sensor"], ep, np.arange(n)))
        raw = torch.as_tensor(np.concatenate(frames), device="cuda")
        fix = torch.as_tensor(np.concatenate(fixes), device="cuda").long()
        with torch.autocast("cuda", torch.bfloat16):
            for ix in torch.arange(len(raw), device="cuda").split(512):
                x = raw[ix]
                g = fix[ix]
                p, v = m.perception.periphery(x)
                sharp = m.perception.sharp(M.crop(x, g))
                vec = features(m.belief, p, sharp, v, g)
                ev[start[lo] + ix.cpu().numpy()] = vec.half().cpu().numpy()
        if lo % 384 == 0:
            print(role, lo, count, flush=True)
    meta = {k: np.concatenate(v) for k, v in meta.items()}
    latest = start[site] + rows[:, 1]
    assert np.array_equal(meta["action"][latest], rows[:, 5])
    assert np.array_equal(meta["fix"][latest], np.load(OLD / f"cached_{role}" / "fix.npy"))
    assert np.isfinite(ev[:2000]).all()
    ev.flush()
    del ev
    tmp.replace(RUN / f"ev_{role}.npy")
    np.savez_compressed(
        RUN / f"metadata_{role}.npz", **meta, latest=latest, first=start[site], lengths=lengths, owners=owners
    )
    print(role, "done", count, flush=True)


@torch.no_grad()
def main():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.30)
    ck = torch.load(AP / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)
    m = M.M0(ck["cfg"]).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    m.cuda()
    split = D.load_split(m.cfg)
    tic = time.monotonic()
    for role in ["valid", "train", "dev"]:
        if (RUN / f"metadata_{role}.npz").exists():
            continue
        eps = split["dev" if role == "dev" else "train"]
        if role == "dev":
            off = D.frame_offsets(eps)
            tape = np.load(AP / "s1/results.samples.npz")["gaze_history"]
        else:
            t = np.load(P / "20261216_aw1_readouts/run/tape.npz")
            off = t["offset"]
            tape = C.CENTRES.numpy()[t["window"]]
        rows = np.load(OLD / f"sites_{role}.npz")["rows"]
        roll(m, eps, off, tape, rows, role)
        print(round(time.monotonic() - tic, 1), torch.cuda.max_memory_allocated() / 2**20)
    np.save(RUN / "W.npy", m.denoiser.place.location.W.cpu().numpy())


if __name__ == "__main__":
    main()
