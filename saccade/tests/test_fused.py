"""The fused CUDA kernels (saccade/fused.py) against the native bf16 code they replace (AGENT.md decision 3 item 7)."""
import pytest
import torch

from saccade import fused as FU, model as M, train as TR
from saccade.gaze_rollout import current_tokens, physical_base

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")


def denoiser(seed=3):
    cfg = TR.load_cfg()
    torch.manual_seed(seed)
    den = M.Denoiser(cfg).cuda()
    with torch.no_grad():                                                # leave adaLN-Zero's zeros: every route active
        for m in [b.mod for b in den.blocks] + [den.final_mod, *den.out, den.record_read[-1]]:
            m.weight.normal_(std=.03), m.bias.normal_(std=.03)
        loc = den.place.location                                         # spatial RoPE's phases, non-trivial
        loc.W.normal_(), loc.psi.normal_(), loc.world.copy_(torch.rand(M.N, device="cuda") > .3)
    return cfg, den


def native_and_fused(fn):
    out = []
    for enabled in (False, True):
        FU.ENABLED = enabled
        try:
            out.append(fn())
        finally:
            FU.ENABLED = True
    return out


def close(a, b, tol):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)) < tol


def test_training_pass_matches_native_forward_and_backward():
    """The chunked factorised pass: per-group adaLN, fused QK-norm and rotary, SwiGLU, windowed temporal attention with
    past glimpses and an episode boundary inside the chunk."""
    cfg, den = denoiser()
    B, T, K = 2, 12, den.K
    g = torch.Generator(device="cuda").manual_seed(5)
    pc = cfg["perception"]
    x = (torch.randn(B, T, M.N, pc["periphery"]["token_dim"], device="cuda", generator=g),
         torch.randn(B, T, M.G, pc["fovea"]["token_dim"], device="cuda", generator=g),
         torch.randn(B, T, pc["lighting"]["dim"], device="cuda", generator=g))
    memory = (torch.randn(B, T, K, den.W, device="cuda", generator=g),
              torch.randn(B, T, M.N, M.Record.size(cfg), device="cuda", generator=g))
    code = tuple(torch.randint(0, 36, (B, T), device="cuda", generator=g) for _ in range(2))
    prev = torch.randint(-1, 17, (B, T), device="cuda", generator=g)
    fix = torch.randint(1, 8, (B, T, 2), device="cuda", generator=g)
    episode = torch.tensor([[1] * 5 + [2] * 7, [3] * 12], device="cuda")
    valid = torch.ones(B, T, dtype=torch.bool, device="cuda")
    valid[1, 3] = False
    weight = [torch.randn(z.shape, device="cuda", generator=g) for z in x]
    pos = torch.randint(-1, 2, (B, T, 2), device="cuda", generator=g).cumsum(1)

    def run():
        den.zero_grad(set_to_none=True)
        xs = tuple(z.clone().requires_grad_(True) for z in x)
        with torch.autocast("cuda", torch.bfloat16):
            out = den(xs, code, prev, memory, fix, episode, valid, pos=pos)
        sum((o.float() * w).sum() for o, w in zip(out, weight)).backward()
        return ([o.detach() for o in out], [z.grad for z in xs],
                {n: p.grad.clone() for n, p in den.named_parameters() if p.grad is not None})

    (on, gn, pn), (of, gf, pf) = native_and_fused(run)
    assert pn.keys() == pf.keys()
    assert all(close(a, b, 1e-2) for a, b in zip(of, on))
    assert all(close(a, b, 2e-2) for a, b in zip(gf, gn))
    assert all(close(pf[k], pn[k], 3e-2) for k in pn), max((float((pf[k] - pn[k]).norm() / pn[k].norm()), k) for k in pn)


def test_look_pass_matches_native():
    """The look pass's fused rotary and adaLN inside current_tokens (no gradient, one frame per stream)."""
    cfg, den = denoiser(7)
    den.eval()
    B = 16
    g = torch.Generator(device="cuda").manual_seed(9)
    p = torch.randn(B, 1, M.N, den.inp[0].in_features, device="cuda", generator=g)
    v = torch.randn(B, 1, den.inp[2].in_features, device="cuda", generator=g)
    b = torch.randn(B, 1, den.K, den.W, device="cuda", generator=g)
    rec = torch.randn(B, 1, M.N, den.record_read[0].in_features, device="cuda", generator=g)
    code = torch.ones(B, 1, dtype=torch.long, device="cuda")
    fix = torch.randint(1, 8, (B, 1, 2), device="cuda", generator=g)
    _, angle = den.embed((p, torch.zeros(B, 1, M.G, den.inp[1].in_features, device="cuda"), v), (b, rec), fix)
    a = angle.index_select(-2, den.phys)[:1].unsqueeze(-3)
    rotary = (a.cos().contiguous(), a.sin().contiguous())
    t = den.time_angles(torch.tensor(0., device="cuda"), torch.randint(-9, 9, (B, 1, 2), device="cuda", generator=g)).unsqueeze(-3)

    def run():
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            return current_tokens(den, physical_base(den, p, v, rec, code, code), b, rotary, (t.cos(), t.sin())).float()
    native, fused = native_and_fused(run)
    assert close(fused, native, 1e-2)
