"""Recover actual Mamba read inputs on the old all-looks archive, using its measured fixation history."""

from pathlib import Path
import torch, numpy as np, time, sys, json

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
P = ROOT.parent
OLD = P / "20261219_phase4"
sys.path.insert(0, str(OLD))
from fresh import gpu_check
from saccade import data as D, train as T, model as M


@torch.no_grad()
def run():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.51)
    from importlib import import_module

    sys.path.insert(0, str(P / "20261218_memory_in_belief"))
    import memory_model as mm

    ck = torch.load(
        P.parent / "saccade_ap1/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True
    )
    m = M.M0(ck["cfg"]).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    b = m.belief
    b.read = mm.Read()
    learned = torch.load(
        P / "20261218_memory_in_belief/run/final_1800.pt", weights_only=False, map_location="cpu", mmap=True
    )["belief"]
    b.load_state_dict(learned)
    m.cuda().requires_grad_(False)
    assert not m.record.fovea
    split = D.load_split(m.cfg)
    tic = time.monotonic()
    report = {}
    for role in ["dev", "train"]:
        z = dict(np.load(OLD / "run" / f"metadata_{role}.npz"))
        rows = np.load(P / "20261217_active_recollection/run" / f"sites_{role}.npz")["rows"]
        X = np.load(OLD / "run" / f"ev_{role}.npy", mmap_mode="r")
        eps = split[role]
        start = np.r_[0, z["lengths"].cumsum()[:-1]]
        prefix = np.lib.format.open_memmap(
            RUN / f"rows_{role}.npy", "w+", dtype="float16", shape=(len(X), 1296 + 256)
        )
        queries = np.empty((len(rows), 512), "f")
        err = []
        bs = 6
        for lo in range(0, len(start), bs):
            if not lo % 180:
                gpu_check()
            ids = np.arange(lo, min(lo + bs, len(start)))
            length = int(z["lengths"][ids].max())
            index = start[ids, None] + np.minimum(np.arange(length), z["lengths"][ids, None] - 1)
            ft = []
            for j in ids:
                n = z["lengths"][j]
                frames = D.frames_of(eps[z["owners"][j]], 0, int(n) - 1)
                ft.append(frames[np.arange(length).clip(max=n - 1)])
            raw = torch.tensor(np.stack(ft), device="cuda")
            ev = torch.tensor(np.asarray(X[index]), device="cuda").float()
            fix = torch.tensor(z["fix"][index], device="cuda").long()
            with torch.autocast("cuda", torch.bfloat16):
                p, v = m.perception.periphery(raw)
                g = ev[..., 256:832].unflatten(-1, (9, 64))
                if not lo % 120:
                    check = m.perception.sharp(M.crop(raw, fix).flatten(0, 1)).reshape_as(g)
                    err.append(
                        [
                            float((v.float() - ev[..., -8:]).square().mean().sqrt()),
                            float((check.float() - g).square().mean().sqrt()),
                        ]
                    )
                ob = M.Percept(p.float(), g, v.float(), fix)
                sensory = mm.sensory(b, ob)
                reset = torch.zeros_like(fix[..., 0], dtype=torch.bool)
                reset[:, 0] = True
                _, rs = m.record.scan(ob.p, reset, m.record.zero(len(ids), "cuda"))
                emb = b.percept_embed(ob, rs)
                del rs
                act = torch.tensor(z["action"][index], device="cuda").long()
                r = torch.tensor(z["outcome"][index], device="cuda").float().roll(1, 1)
                r[:, 0] = 0
                tok = b.tokens(emb, r[..., 0], r[..., 1].bool(), act)
                y = tok
                st = b.initial(len(ids), "cuda")
                for ii in range(mm.C["before_mixer"]):
                    y = y + b.mixers[ii](b.norms[ii](y), st[ii], backend="contiguous")[0]
                query = torch.cat((y[:, ::2], tok[:, ::2]), -1)
            flat = torch.cat((p.float().flatten(-2), sensory.float()), -1).half().cpu().numpy()
            for i, j in enumerate(ids):
                n = z["lengths"][j]
                use = np.flatnonzero(rows[:, 0] == z["owners"][j])
                assert np.array_equal(index[i, rows[use, 1]], z["latest"][use])
                queries[use] = query[i, rows[use, 1]].float().cpu().numpy()
                prefix[start[j] : start[j] + n] = flat[i, :n]
            if not lo % 180:
                print(
                    role,
                    lo,
                    round(time.monotonic() - tic, 1),
                    int(torch.cuda.max_memory_allocated() / 2**20),
                    err[-1],
                    flush=True,
                )
        assert np.isfinite(queries).all() and np.max(err) < 0.003
        prefix.flush()
        np.save(RUN / f"q_{role}.npy", queries)
        report[role] = dict(n=len(X), sites=len(queries), rms_max=np.max(err, axis=0).tolist())
        print(role, "done", report[role], flush=True)
    (ROOT / "inputs.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
