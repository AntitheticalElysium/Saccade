"""Read-only feature extraction and marginal costs on the AP1 checkpoint."""

from pathlib import Path
import json
import time
import numpy as np
import torch
from saccade import model as M

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "run"
DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
CHECK = ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
GROUPS = [0, 1, 2, 3, 9, 10, 11, 12]


def init():
    torch.cuda.set_per_process_memory_fraction(0.55)
    ck = torch.load(CHECK, map_location="cpu", weights_only=False, mmap=True)
    model = M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    return model.eval().requires_grad_(False).cuda()


def inputs(g, n=24, stop=None):
    z = dict(np.load(DATA / f"meta{g}.npz"))
    take = slice(0, n)

    def read(key):
        a = np.load(DATA / f"{g}_{key}.npy", mmap_mode="r")
        return torch.tensor(a[take, :stop], device="cuda")

    return M.Percept(read("p").float(), read("g").float(), read("v").float(), read("fix").long()), z


def cut(p, a, b):
    return M.Percept(*(t[:, a:b] for t in (*p.parts(), p.fix)))


def sensory(h, p):
    loc = M.window(p.fix)
    g = h.spatial_fusion(p, loc)
    canvas = p.g.new_zeros(*g.shape[:-2], 81, g.shape[-1]).scatter(
        -2, loc[..., None].expand_as(g), g.to(p.g.dtype)
    )
    mask = p.g.new_zeros(*g.shape[:-2], 81).scatter(-1, loc, 1.0)
    return h.percept_in(torch.cat([p.p.flatten(-2), canvas.flatten(-2), mask, p.v], -1))


def summarize(model, p, reset, tile, both):
    state = model.record.zero(len(p.p), "cuda")
    result = []
    for a in range(0, p.p.shape[1], tile):
        b = a + tile
        q = cut(p, a, b)
        _, after = model.record.scan(q.p, reset[:, a:b], state)
        state = after[:, -1].clone()
        if both:
            bare = sensory(model.belief, q)
            full = bare + model.belief.record_in(after)
            result.append(torch.stack([bare, full], 2))
        else:
            result.append(model.belief.percept_embed(q, after))
        del after, _
    return torch.cat(result, 1)


def bench(fn, n):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    stats = []
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for _ in range(n):
        torch.cuda.synchronize()
        tic = time.monotonic()
        v = fn()
        torch.cuda.synchronize()
        stats.append((time.monotonic() - tic) * 1000)
        del v
    return dict(
        ms=np.percentile(stats, [10, 50, 90]).tolist(),
        extra_MiB=(torch.cuda.max_memory_allocated() - base) / 2**20,
        n=n,
    )


@torch.no_grad()
def profile(m):
    p, z = inputs(0, 1, 5000)
    h = m.belief
    reset = torch.tensor(z["first"][:1, :5000], device="cuda")
    example = cut(p, 0, 32)
    _, after = m.record.scan(example.p, reset[:, :32], m.record.zero(1, "cuda"))
    with torch.autocast("cuda", torch.bfloat16):
        ref = h.percept_embed(example, after)
        direct = sensory(h, example) + h.record_in(after)
        diff = (ref - direct).abs().max().item()
        assert diff == 0
        dummy = torch.zeros(1, 5000, h.percept_in.in_features, device="cuda")
        # Attention-core comparisons exclude scoring rule variants, K/V formation and historical loads.
        q = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 4, 5000, 64, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        cap = dict(parity=diff, record_dim=m.record.dim, percept_dim=h.percept_in.in_features)
        cap["linear"] = bench(lambda: h.percept_in(dummy), 30)
        cap["sensory"] = bench(lambda: sensory(h, p), 30)
        cap["attention"] = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v), 30)
        cap["history"] = bench(lambda: summarize(m, p, reset, 128, False), 5)
    print(cap)
    (ROOT / "timing.json").write_text(json.dumps(cap, indent=1) + "\n")


@torch.no_grad()
def save(m, g):
    tic = time.monotonic()
    dst = OUT / f"features{g}.npy"
    if dst.exists():
        return
    top = int(np.load(DATA / f"meta{g}.npz")["length"].max())
    # Limit the current live batch on the small card.
    tmp = OUT / f"f{g}_part.npy"
    mem = np.lib.format.open_memmap(tmp, "w+", dtype=np.float32, shape=(24, top, 2, 256))
    for lo in range(0, 24, 8):

        def read(key):
            a = np.load(DATA / f"{g}_{key}.npy", mmap_mode="r")
            return torch.tensor(a[lo : lo + 8, :top], device="cuda")

        p = M.Percept(read("p").float(), read("g").float(), read("v").float(), read("fix").long())
        r = torch.tensor(np.load(DATA / f"meta{g}.npz")["first"][lo : lo + 8, :top], device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            z = summarize(m, p, r, 24, True)
        assert z.isfinite().all()
        mem[lo : lo + 8] = z.float().cpu().numpy()
        del p, z
    mem.flush()
    del mem
    tmp.replace(dst)
    print(
        g, top, round(time.monotonic() - tic, 2), int(torch.cuda.max_memory_allocated() / 2**20), flush=True
    )


if __name__ == "__main__":
    m = init()
    profile(m)
    for g in GROUPS:
        save(m, g)
