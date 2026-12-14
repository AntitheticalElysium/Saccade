"""Independent CPU parity checks of cue injection, observation timing and chunk/stream layout."""

import json

import torch

from saccade import model as M
from saccade import train as T

from .common import ORIG, OUT, Cue


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(41403)
    cfg = T.load_cfg()
    base = torch.load(ORIG / "train_ridge_73034_96_16/world.pt", map_location="cpu", mmap=True, weights_only=True)
    B, L = 2, 11
    rows = torch.arange(L)[None].expand(B, -1)
    uid = torch.ones_like(rows)
    valid = torch.ones_like(rows, dtype=torch.bool)
    valid[:, 0] = False
    error = {}
    h = cfg["denoiser"]["width"]
    rec_dim = M.M0(cfg).record.dim
    for kind in ("global", "remap", "identity"):
        den = M.M0(cfg).denoiser.eval()
        den.load_state_dict({k[9:]: v for k, v in base.items() if k.startswith("denoiser.")})
        p, g, v = (torch.randn(B, L, *shape) for shape in [(81, 16), (9, 64), (8,)])
        fix = torch.randint(1, 8, (B, L, 2))
        act = torch.zeros_like(uid)
        code = torch.full_like(uid, 33)
        mem = (torch.randn(B, L, den.K, h), torch.randn(B, L, 81, rec_dim))
        direct = den((p, g, v), code, act, mem, fix, uid, valid)
        cue = Cue(den, kind)
        delta = torch.tensor(
            [[[1, 0], [0, 0], [-1, 0], [0, 1], [0, -1], [0, 1], [0, 0], [0, 0], [1, 0], [0, 0], [0, 1]]]
        ).expand(B, -1, -1)
        prev = torch.cat([torch.zeros_like(p[:, :1]), p[:, :-1]], 1)
        cue.prepare(delta, prev, valid, torch.tensor([False, True]))
        zero = den((p, g, v), code, act, mem, fix, uid, valid)
        assert all(torch.equal(x, y) for x, y in zip(zero, direct))
        for param in cue.net.parameters():
            param.copy_(torch.randn_like(param) * 0.07)
        cv = cue.signal(B)
        sub = cue.signal(1)
        assert torch.equal(sub, cv[1:]) or torch.allclose(sub, cv[1:], atol=1e-5, rtol=1e-5)
        assert cv[:, 0].abs().max() == 0
        changed_prev = prev.clone()
        changed_prev[:, 8:] += 999
        cue.prepare(delta, changed_prev, valid)
        assert torch.equal(cue.signal(B)[:, :8], cv[:, :8])
        cue.prepare(delta, prev, valid)
        chunk = den((p, g, v), code, act, mem, fix, uid, torch.ones_like(valid))
        cache = den.new_cache()
        stack = []
        for t in range(L):
            s = slice(t, t + 1)
            cue.prepare(delta[:, s], prev[:, s], valid[:, s])
            one, new = den.step(
                (p[:, s], g[:, s], v[:, s]), code[:, s], act[:, s], tuple(z[:, s] for z in mem), fix[:, s], cache
            )
            cache = den.commit(cache, new)
            stack.append(one[0])
        y = torch.cat(stack, 1)
        rel = float((y - chunk[0]).norm() / chunk[0].norm())
        assert rel < 4e-5, (kind, rel)
        error[kind] = dict(
            zero_equal=True, suffix_causal=True, reset_masked=True, teacher_subset=True, stream_relative=rel
        )
    (OUT / "preflight.json").write_text(json.dumps(error, indent=2) + "\n")
    print(error)


if __name__ == "__main__":
    main()
