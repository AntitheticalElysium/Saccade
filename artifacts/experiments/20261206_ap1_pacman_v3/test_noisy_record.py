"""CPU checks of v3's history contract (PLAN.md 1-2) on a reduced-width denoiser with v2's structure.
PYTHONPATH=. .venv/bin/python -m pytest -q artifacts/experiments/20261206_ap1_pacman_v3/test_noisy_record.py"""
import importlib
from types import SimpleNamespace

import pytest
import torch

from saccade import model as M

NR = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v3.noisy_record")
V2 = importlib.import_module("artifacts.experiments.20261204_ap1_pacman_v2.train")


@pytest.fixture(scope="module")
def parts():
    torch.manual_seed(1206)
    cfg = V2.recipe()
    cfg["denoiser"].update(width=48, heads=3, cond_channels=48, mlp_hidden=96)
    cfg["record"].update(modes=4)
    den, record = M.Denoiser(cfg).eval(), M.Record(cfg)
    with torch.no_grad():                                               # a fresh adaLN-Zero network is nearly inert
        for blk in den.blocks:
            blk.mod.bias.normal_(0, .15)
        for out in den.out:
            out.weight.normal_(0, .08)
        den.record_read[-1].weight.normal_(0, .08)
    B, L = 2, 12
    first = torch.zeros(B, L, dtype=torch.bool)
    first[:, 0], first[1, 7] = True, True
    x0 = tuple(torch.randn(B, L, *s, p.in_features) for s, p in zip(((M.N,), (M.G,), ()), den.inp))
    return SimpleNamespace(cfg=cfg, den=den, record=record, B=B, L=L, first=first, episode=first.cumsum(1),
                           valid=torch.ones(B, L, dtype=torch.bool), x0=x0, action=torch.randint(5, (B, L)),
                           belief=torch.randn(B, L, den.K, den.W), fix=torch.randint(1, 8, (B, L, 2)))


def inputs(t, levels):
    k = t.den.k_max
    tau = [s.float() / k for s in M._parts(tuple(l[0] for l in levels))]
    return tuple((1 - M._bcast(a, x)) * torch.randn_like(x) + M._bcast(a, x) * x for x, a in zip(t.x0, tau))


def code(t, levels):
    return tuple(M.shortcut_code(a, b, t.den.k_max) for a, b in levels)


def test_one_pass_student_is_the_native_forward(parts):
    t = parts
    levels = [M.shortcut_levels((t.B, t.L), t.den.k_max, torch.ones(t.B, dtype=torch.bool), "cpu") for _ in range(2)]
    zt = inputs(t, levels)
    reads, _ = t.record.scan(t.record.input(zt[0], zt[1], t.fix), t.first, t.record.zero(t.B))
    args = (t.action, (t.belief, reads), t.fix, t.episode, t.valid)
    bank = []
    with torch.no_grad():
        ours, native = NR.forward(t.den, zt, code(t, levels), *args, bank), t.den(zt, code(t, levels), *args)
    assert len(bank) == sum(b.temporal for b in t.den.blocks)
    for a, b in zip(ours, native):
        assert torch.equal(a, b)


def test_teachers_keep_the_student_history(parts):
    """A teacher query equals a causal forward per frame in which only that frame's input and code change."""
    t = parts
    levels = [M.shortcut_levels((t.B, t.L), t.den.k_max, torch.ones(t.B, dtype=torch.bool), "cpu") for _ in range(2)]
    zt = inputs(t, levels)
    reads, _ = t.record.scan(t.record.input(zt[0], zt[1], t.fix), t.first, t.record.zero(t.B))
    args = (t.action, (t.belief, reads), t.fix, t.episode, t.valid)
    half = [(s, e + 1) for s, e in levels]
    moved = tuple(z + .3 * torch.randn_like(z) for z in zt)
    bank = []
    with torch.no_grad():
        NR.forward(t.den, zt, code(t, levels), *args, bank)
        teacher = NR.query(t.den, moved, code(t, half), *args, bank)
        for f in range(t.L):
            x = tuple(torch.cat([z[:, :f], m[:, f:f + 1]], 1) for z, m in zip(zt, moved))
            c = tuple(torch.cat([a[:, :f], b[:, f:f + 1]], 1) for a, b in zip(code(t, levels), code(t, half)))
            ref = t.den(x, c, t.action[:, :f + 1], (t.belief[:, :f + 1], reads[:, :f + 1]), t.fix[:, :f + 1],
                        t.episode[:, :f + 1], t.valid[:, :f + 1])
            for a, b in zip(teacher, ref):
                torch.testing.assert_close(a[:, f], b[:, -1], atol=2e-5, rtol=1e-4)


def test_flow_term_is_the_native_loss(parts):
    """Without bootstrap rows the one-pass loss is M.shortcut_loss on the same levels and noisy inputs."""
    t = parts
    sc = t.cfg["edm"]["shortcut"]
    none = torch.zeros(t.B, dtype=torch.bool)
    levels = [M.shortcut_levels((t.B, t.L), t.den.k_max, none, "cpu") for _ in range(2)]
    noise = tuple(torch.randn_like(x) for x in t.x0)
    tau = [s.float() / t.den.k_max for s in M._parts(tuple(l[0] for l in levels))]
    zt = tuple((1 - M._bcast(a, x)) * n + M._bcast(a, x) * x for x, n, a in zip(t.x0, noise, tau))
    mem = (t.belief, torch.randn(t.B, t.L, M.N, t.record.dim))
    args = (t.action, mem, t.fix, t.episode, t.valid, sc, none, True)
    with torch.no_grad():
        ours = NR.one_pass_loss(t.den, t.x0, *args, levels, zt)
        native = M.shortcut_loss(t.den, t.x0, *args, levels, noise)
    torch.testing.assert_close(ours, native, atol=1e-6, rtol=1e-6)


def test_the_carry_makes_chunking_invisible(parts):
    """Two chunks overlapping by the prefix, carried as p1 carries them, give the second chunk the record reads and
    noisy inputs of one scan over the whole sequence; the prefix frames keep their draws and levels."""
    t, P, k = parts, 4, parts.den.k_max
    B, L = t.B, t.L
    boot = torch.zeros(B, dtype=torch.bool)
    state = NR.initial(SimpleNamespace(record=t.record, denoiser=t.den), B, P, "cpu")
    one = tuple(x[:, :8] for x in t.x0)
    levels1, z1 = NR.draw((tuple(torch.cat([torch.zeros_like(x[:, :P]), x], 1) for x in one)), state, P, k, boot)
    first1 = torch.cat([torch.zeros(B, P, dtype=torch.bool), t.first[:, :8]], 1)
    fix1 = torch.cat([torch.ones(B, P, 2, dtype=torch.long), t.fix[:, :8]], 1)
    r1, after1 = t.record.scan(t.record.input(z1[0], z1[1], fix1), first1, state["noisy"])
    n1 = first1.shape[1]
    carried = {"noisy": after1[:, n1 - P - 1], **{n: z[:, n1 - P:] for n, z in zip(NR.PARTS, z1)},
               **{n: v[:, n1 - P:] for n, v in zip(NR.LEVELS, (*levels1[0], *levels1[1]))}}
    two = tuple(x[:, 8 - P:] for x in t.x0)                              # frames 4..11: the prefix is frames 4..7
    levels2, z2 = NR.draw(two, carried, P, k, boot)
    for a, b in zip(z2, z1):
        assert torch.equal(a[:, :P], b[:, n1 - P:])
    assert all(torch.equal(a[0][:, :P], b[0][:, n1 - P:]) for a, b in zip(levels2, levels1))
    r2, _ = t.record.scan(t.record.input(z2[0], z2[1], t.fix[:, 8 - P:]), t.first[:, 8 - P:], carried["noisy"])
    whole = tuple(torch.cat([a[:, P:], b[:, P:]], 1) for a, b in zip(z1, z2))   # frames 0..7, then 8..11
    rw, _ = t.record.scan(t.record.input(whole[0], whole[1], t.fix), t.first, t.record.zero(B))
    torch.testing.assert_close(r2, rw[:, 8 - P:], atol=0, rtol=0)
    torch.testing.assert_close(r1[:, P:], rw[:, :8], atol=0, rtol=0)


def test_branch_mix(monkeypatch):
    E = lambda T, n: SimpleNamespace(T=T, name=n)
    base = {"train": [E(999, "a")] * 85, "monitor": [E(5, "m")], "dev": [E(5, "d")], "final": []}
    extra = {"train": [E(63, "b")] * 50, "monitor": [], "dev": [], "final": []}
    monkeypatch.setitem(NR.ORIGINAL, "load_split", lambda cfg: extra if cfg["data"]["corpus"] == "b" else
                        {k: list(v) for k, v in base.items()})
    cfg = {"data": {"corpus": "a", "branches": {"corpus": "b", "repeat_native": 5, "repeat_branches": 3, "prefix": 48}}}
    split = NR.load_split(cfg)
    assert [e.name for e in split["train"]].count("a") == 425 and [e.name for e in split["train"]].count("b") == 150
    assert split["monitor"] == base["monitor"] and split["dev"] == base["dev"]
    s = NR.shares(cfg)
    assert abs(s["branch_observations"] - 150 * 64 / (425 * 1000 + 150 * 64)) < 1e-12
    assert abs(s["branch_suffix_observations"] - 150 * 16 / (425 * 1000 + 150 * 64)) < 1e-12


def test_teachers_on_carried_finest_prefix_frames(parts):
    """A bootstrap row whose carried prefix frames sit on the finest step (a flow row last chunk): finite loss and
    gradients, and the new frames' bootstrap loss unchanged by what the prefix frames' teacher does."""
    t, P = parts, 4
    k, e_max = t.den.k_max, t.den.k_max.bit_length() - 1
    boot = torch.ones(t.B, dtype=torch.bool)
    levels = [M.shortcut_levels((t.B, t.L), k, boot, "cpu") for _ in range(2)]
    levels = [(s, torch.cat([torch.full_like(e[:, :P], e_max), e[:, P:]], 1)) for s, e in levels]
    zt = inputs(t, levels)
    reads, _ = t.record.scan(t.record.input(zt[0], zt[1], t.fix), t.first, t.record.zero(t.B))
    t.den.train()
    loss = NR.one_pass_loss(t.den, t.x0, t.action, (t.belief, reads), t.fix, t.episode, t.valid,
                            t.cfg["edm"]["shortcut"], boot, True, levels, zt)
    loss[:, P:].mean().backward()
    t.den.eval()
    assert torch.isfinite(loss).all()
    assert all(torch.isfinite(p.grad).all() for p in t.den.parameters() if p.grad is not None)
    t.den.zero_grad()
