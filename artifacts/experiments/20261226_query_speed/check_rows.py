"""Locate an unexpected panel-size effect on the original attention, holding Q, K and V bitwise fixed."""

import json, inspect
from base import torch, WORLD, DIR
from variants import install
import check_local as t
import torch.nn.functional as F
from gpu_checks import interval


@torch.no_grad()
def main():
    t.dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(0.84)
    torch.manual_seed(20261226)
    w, mo, f, cfg, ck = t.load()
    template = inspect.getsource(t.seam)
    scope = vars(t).copy()
    exec(template[: template.index("    rows = []")] + "    return st,seen,history\n", scope)
    st, seen, past = scope["seam"](w, mo, f, cfg, ck, 256, 64, 5120)
    with t.mode(), install("pack"):
        here, kin = mo.present(f, seen)
        there = torch.cat([f.there(), f.on.new_ones(5)])
        k, v, b = mo.remember(f, st, seen, draw=torch.Generator("cuda").manual_seed(295))
        # A real fitted memory query on representative-scale input.
        q = mo.asks["0"].pose(torch.randn(256, 2, 8, 256, device="cuda"), there, here, b).to(k.dtype)
        assert torch.isfinite(q).all()
        out = {}

        def on(n):
            return torch.cat(
                [
                    F.scaled_dot_product_attention(x[:, None], key[:, None], value[:, None], scale=1.0)[:, 0]
                    for x, key, value in zip(q.split(n), k.split(n), v.split(n))
                ]
            )

        target = on(256)
        for n in [256, 128, 64, 32, 16, 8]:
            actual = on(n)
            info = t.rel(target, actual)
            info["backend"] = torch._fused_sdp_choice(q[:n, None], k[:n, None], v[:n, None], scale=1.0)
            info["ms"] = interval(lambda: on(n), 7, 2)
            out[n] = info
            print(n, info, flush=True)
        (DIR / f"sdpa_{WORLD}.json").write_text(json.dumps(out, indent=1) + "\n")
        assert out[64]["changed"] == 0


if __name__ == "__main__":
    main()
