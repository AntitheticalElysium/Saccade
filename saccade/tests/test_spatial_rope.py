"""Spatial RoPE in the temporal layers (AGENT.md decision 3 item 7; Codex's 20261214_spatial_motion/parity.py)."""
import pytest
import torch

from saccade import model as M, train as TR


@pytest.fixture(scope="module")
def setup():
    cfg = TR.load_cfg()
    torch.manual_seed(4212)
    den = M.Denoiser(cfg).eval()
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():                                                # non-trivial heads, adaLN and location phases
        for p in den.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.02)
        loc = den.place.location
        loc.W.normal_(generator=g), loc.psi.normal_(generator=g), loc.world.copy_(torch.rand(M.N, generator=g) > .3)
    B, L = 2, 10
    inputs = dict(pos=torch.randint(-1, 2, (B, L, 2), generator=g).cumsum(1), fix=torch.randint(1, 8, (B, L, 2), generator=g),
                  uid=torch.ones(B, L, dtype=torch.long), valid=torch.ones(B, L, dtype=torch.bool),
                  act=torch.randint(0, 17, (B, L), generator=g), code=torch.full((B, L), 27),
                  x=tuple(torch.randn(B, L, *s, generator=g) for s in ((M.N, 16), (M.G, 64), (8,))),
                  memory=(torch.randn(B, L, den.K, den.W, generator=g), torch.randn(B, L, M.N, M.Record.size(cfg), generator=g)))
    return cfg, den, inputs


def run(den, i, **over):
    i = {**i, **over}
    return den(i["x"], i["code"], i["act"], i["memory"], i["fix"], i["uid"], i["valid"], pos=i["pos"])


def test_angles_carry_time_then_place_phases(setup):
    cfg, den, i = setup
    s, loc = den.spatial, den.place.location
    a = den.time_angles(torch.arange(10), i["pos"], i["fix"])
    assert s == 16 and a.shape == (2, 10, M.N + M.G + 1 + den.K, den.f_time.numel())
    torch.testing.assert_close(a[..., :-s], (torch.arange(10.)[:, None, None] * den.f_time[:-s]).expand_as(a[..., :-s]))
    cell = (loc.phase(i["pos"])[..., -s:, None].transpose(-1, -2) + loc.psi[:, -s:]) * loc.world[:, None]
    torch.testing.assert_close(a[..., :M.N, -s:], cell)                  # cells: location + camera offset, 0 off the world
    torch.testing.assert_close(a[..., M.N:M.N + M.G, -s:], cell.gather(-2, M.window(i["fix"])[..., None].expand(-1, -1, -1, s)))
    assert not a[..., M.N + M.G:, -s:].any()                             # lighting and memory tokens: no place
    g = den.time_angles(torch.arange(10), i["pos"], i["fix"], glimpse=True)
    torch.testing.assert_close(g, a[..., M.N:M.N + M.G, :])
    with pytest.raises(ValueError, match="position"):
        den.time_angles(torch.arange(10), None, i["fix"])


@torch.no_grad()
def test_chunked_equals_streaming_and_the_glimpse_pass(setup):
    cfg, den, i = setup
    ref = run(den, i)
    cache, pieces, err = den.new_cache(), [], 0.0
    for j in range(10):
        cut = lambda z: z[:, j:j + 1]
        kept = []
        one, kv = den.step(tuple(map(cut, i["x"])), cut(i["code"]), cut(i["act"]), tuple(map(cut, i["memory"])), cut(i["fix"]),
                           cache, kept, pos=cut(i["pos"]))
        gl = den.glimpse_step(cut(i["x"][1]), cut(i["code"]), cut(i["act"]), cut(i["fix"]), cache, kept, pos=cut(i["pos"]))
        err = max(err, float((gl - one[1]).abs().max()))
        pieces.append(one)
        cache = den.commit(cache, kv)
    rel = [float((torch.cat(p, 1) - r).norm() / r.norm()) for p, r in zip(zip(*pieces), ref)]
    assert max(rel) < 5e-5 and err < 5e-5, (rel, err)


@torch.no_grad()
def test_positions_are_causal_and_episode_bound(setup):
    cfg, den, i = setup
    ref = run(den, i)
    future = i["pos"].clone()
    future[:, 6:] += 42
    assert all(torch.equal(a[:, :6], b[:, :6]) for a, b in zip(ref, run(den, i, pos=future)))
    assert not torch.equal(ref[0][:, 7:], run(den, i, pos=future)[0][:, 7:])   # and they matter
    uid = i["uid"].clone()
    uid[:, 5:] = 2
    before = i["pos"].clone()
    before[:, :5] += 42
    assert all(torch.equal(a[:, 5:], b[:, 5:]) for a, b in zip(run(den, i, uid=uid), run(den, i, uid=uid, pos=before)))
