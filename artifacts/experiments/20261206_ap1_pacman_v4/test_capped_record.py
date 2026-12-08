"""GPU checks of AP1-P4's record law (PLAN.md 1) on the real recipe and real v4 chunks (Mamba's kernels need CUDA).
MAMBA_DETERMINISTIC=1 PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q artifacts/experiments/20261206_ap1_pacman_v4/test_capped_record.py"""
import copy
import importlib

import numpy as np
import pytest
import torch

from saccade import data as D, model as M, train as TR

V4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.train")
CR = V4.CR
DEV = torch.device("cuda")


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(1206)
    cfg = V4.check_recipe(V4.recipe())
    model = M.M0(cfg).to(DEV).eval()
    with torch.no_grad():                                                # a fresh adaLN-Zero network is nearly inert
        for blk in model.denoiser.blocks:
            blk.mod.bias.normal_(0, .15)
        for out in model.denoiser.out:
            out.weight.normal_(0, .08)
        model.denoiser.record_read[-1].weight.normal_(0, .08)
    TR.set_reward_values(model, D.load_split(cfg)["train"][:64])
    eps = D.load_split(cfg)["train"][:64]
    streams = D.Streams(eps, 2, cfg["data"]["context_prefix"], seed=7, targets_offsets=D.frame_offsets(eps))
    chunks = [streams.next(6), streams.next(6)]
    return cfg, model, chunks


def run(fn, model, cfg, chunk, record, seed, boot):
    B = len(chunk["first"])
    torch.manual_seed(seed)
    with torch.no_grad():
        return fn(model, chunk, model.belief.initial(B, DEV), torch.zeros(B, cfg["data"]["context_prefix"] + 1,
                  cfg["belief"]["width"], device=DEV), None, cfg, np.array(boot), 6000, None, record)


@pytest.mark.parametrize("boot", [[False, False], [True, False]])
def test_zero_cap_is_v2(setup, boot):
    """c = 0: every loss term and the carried states are native p1_losses' (flow and bootstrap rows)."""
    cfg, model, chunks = setup
    cfg0 = copy.deepcopy(cfg)
    cfg0["record"]["denoiser_noise"] = 0.0
    state = torch.randn(2, M.N, model.record.dim, device=DEV) * .1
    native = run(CR.ORIGINAL["p1_losses"], model, cfg0, chunks[0], state, 3, boot)
    try:
        M.shortcut_loss = CR.shortcut_loss
        ours = run(CR.p1_losses, model, cfg0, chunks[0], {"raw": state, "capped": state.clone()}, 3, boot)
    finally:
        M.shortcut_loss = CR.ORIGINAL["shortcut_loss"]
    assert native[0].keys() == ours[0].keys()
    for key in native[0]:
        assert torch.equal(native[0][key], ours[0][key]), key
    assert torch.equal(native[3], ours[3]["raw"]) and torch.equal(native[3], ours[3]["capped"])


def test_capped_record_reads_the_students_draw(setup):
    """c = 1/16: the denoiser reads the record scanned over x + c (eps - x), eps the noise its student drew; Mamba's
    record and every non-G1 term are untouched; the carried capped state is that scan's state before the next prefix."""
    cfg, model, chunks = setup
    seen = {}
    original = CR.ORIGINAL["shortcut_loss"]

    def spy(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels=None, noise=None, place=None):
        seen.update(x0=x0, noise=noise, reads=memory[1], fix=fix)
        return original(den, x0, prev_action, memory, fix, episode, valid, sc, bootstrap, start, levels, noise, place)

    state, capped = (torch.randn(2, M.N, model.record.dim, device=DEV) * .1 for _ in range(2))
    native = run(CR.ORIGINAL["p1_losses"], model, cfg, chunks[1], state, 5, [False, False])
    try:
        M.shortcut_loss, CR.ORIGINAL["shortcut_loss"] = CR.shortcut_loss, spy
        ours = run(CR.p1_losses, model, cfg, chunks[1], {"raw": state, "capped": capped}, 5, [False, False])
    finally:
        M.shortcut_loss, CR.ORIGINAL["shortcut_loss"] = original, original
    first = torch.as_tensor(chunks[1]["first"], device=DEV)
    x, n = seen["x0"], seen["noise"]
    ref, after = model.record.scan(model.record.input(x[0] + (n[0] - x[0]) / 16, x[1] + (n[1] - x[1]) / 16, seen["fix"]),
                                   first, capped)
    assert torch.equal(seen["reads"], ref)
    L, P = first.shape[1], cfg["data"]["context_prefix"]
    assert torch.equal(ours[3]["capped"], after[:, L - P - 1]) and torch.equal(ours[3]["raw"], native[3])
    assert not torch.equal(ours[0]["g1"], native[0]["g1"])
    for key in native[0]:
        if key != "g1":
            assert torch.equal(native[0][key], ours[0][key]), key
    rms = float(((x[0] + (n[0] - x[0]) / 16) - x[0]).float().pow(2).mean().sqrt())
    assert 0.03 < rms < 0.2, rms                                          # the write's perturbation at the measured scale


def test_outside_a_chunk_is_saccades_loss(setup):
    cfg, model, chunks = setup
    assert not CR.CHUNK
    x0 = tuple(torch.randn(2, 4, *s, p.in_features, device=DEV) for s, p in zip(((M.N,), (M.G,), ()), model.denoiser.inp))
    args = (torch.randint(5, (2, 4), device=DEV), (torch.randn(2, 4, model.denoiser.K, model.denoiser.W, device=DEV),
            torch.randn(2, 4, M.N, model.record.dim, device=DEV)), torch.randint(1, 8, (2, 4, 2), device=DEV),
            torch.zeros(2, 4, dtype=torch.long, device=DEV), torch.ones(2, 4, dtype=torch.bool, device=DEV),
            cfg["edm"]["shortcut"], torch.zeros(2, dtype=torch.bool, device=DEV), False)
    torch.manual_seed(9)
    with torch.no_grad():
        a = CR.shortcut_loss(model.denoiser, x0, *args)
    torch.manual_seed(9)
    with torch.no_grad():
        b = CR.ORIGINAL["shortcut_loss"](model.denoiser, x0, *args)
    assert torch.equal(a, b)
