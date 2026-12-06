"""GPU checks of the fine-tune arm (PLAN.md) on v4's ckpt_10 and real v4 chunks (Mamba's kernels need CUDA).
MAMBA_DETERMINISTIC=1 PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q artifacts/experiments/20261207_ap1p4_finetune/test_caer_eye.py"""
import copy
import importlib

import numpy as np
import pytest
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR, model as M, train as TR
from saccade.gaze_credit import Credit

FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
CE, CR = FT.CE, FT.CE.CR
DEV = torch.device("cuda")


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(1207)
    cfg = FT.check_recipe(FT.recipe())
    ck = torch.load(FT.SOURCE, map_location="cpu", weights_only=False)
    model = M.M0(ck["cfg"]).to(DEV).eval()
    model.load_state_dict(ck["model"])
    eps = D.load_split(cfg)["train"][:64]
    streams = D.Streams(eps, 2, cfg["data"]["context_prefix"], seed=7, targets_offsets=D.frame_offsets(eps))
    return cfg, model, [streams.next(16), streams.next(16)]


def run(fn, model, cfg, chunk, record, seed, boot, **kw):
    B = len(chunk["first"])
    torch.manual_seed(seed)
    with torch.no_grad():
        return fn(model, chunk, model.belief.initial(B, DEV), torch.zeros(B, cfg["data"]["context_prefix"] + 1,
                  cfg["belief"]["width"], device=DEV), None, cfg, np.array(boot), 6000, None, record, **kw)


def test_unit_weights_are_saccades_loss(setup):
    """The weighted copy with every cell at weight 1 is M.shortcut_loss, flow and bootstrap rows."""
    cfg, model, _ = setup
    den, sc = model.denoiser, cfg["edm"]["shortcut"]
    x0 = tuple(torch.randn(2, 6, *s, p.in_features, device=DEV) for s, p in zip(((M.N,), (M.G,), ()), den.inp))
    boot = torch.tensor([True, False], device=DEV)
    levels = [M.shortcut_levels((2, 6), den.k_max, boot, DEV) for _ in range(2)]
    noise = tuple(torch.randn_like(x) for x in x0)
    args = (torch.randint(5, (2, 6), device=DEV), (torch.randn(2, 6, den.K, den.W, device=DEV),
            torch.randn(2, 6, M.N, model.record.dim, device=DEV)), torch.randint(1, 8, (2, 6, 2), device=DEV),
            torch.zeros(2, 6, dtype=torch.long, device=DEV), torch.ones(2, 6, dtype=torch.bool, device=DEV), sc, boot, True)
    with torch.no_grad(), TR.autocast(DEV, cfg):
        ours = CE.weighted_loss(den, x0, *args, levels, noise, torch.ones(2, 6, M.N, 1, device=DEV))
        native = CE.ORIGINAL["shortcut_loss"](den, x0, *args, levels, noise)
    assert torch.equal(ours, native)


def test_caer_off_is_v4(setup):
    """Without CAER every loss term and both carried states are v4's arm (capped_record.p1_losses) bit for bit."""
    cfg, model, chunks = setup
    v4cfg = FT.V4.recipe()
    state = {"raw": torch.randn(2, M.N, model.record.dim, device=DEV) * .1, "capped": torch.randn(2, M.N, model.record.dim, device=DEV) * .1}
    try:
        M.shortcut_loss = CR.shortcut_loss
        v4 = run(CR.p1_losses, model, v4cfg, chunks[0], {k: v.clone() for k, v in state.items()}, 3, [True, False])
        M.shortcut_loss = CE.shortcut_loss
        ours = run(CE.p1_losses, model, cfg, chunks[0], {k: v.clone() for k, v in state.items()}, 3, [True, False], caer=False)
    finally:
        M.shortcut_loss = CE.ORIGINAL["shortcut_loss"]
    for key in v4[0]:
        assert torch.equal(v4[0][key], ours[0][key]), key
    assert all(torch.equal(v4[3][k], ours[3][k]) for k in ("raw", "capped"))


def test_caer_weights(setup):
    """Soft CAER: kept streams' weights 0.9 rho + 0.1 with rho of mean 1 per stream; dropped streams weight 1."""
    cfg, model, chunks = setup
    den = model.denoiser
    B, L = 4, 6
    x0 = tuple(torch.randn(B, L, *s, p.in_features, device=DEV) for s, p in zip(((M.N,), (M.G,), ()), den.inp))
    mem = (torch.randn(B, L, den.K, den.W, device=DEV), torch.randn(B, L, M.N, model.record.dim, device=DEV))
    rest = (torch.randint(1, 8, (B, L, 2), device=DEV), torch.zeros(B, L, dtype=torch.long, device=DEV),
            torch.ones(B, L, dtype=torch.bool, device=DEV))
    torch.manual_seed(0)
    with TR.autocast(DEV, cfg):
        w, dropped = CE.caer_weights(den, x0, torch.randint(1, 5, (B, L), device=DEV), mem, *rest, den.k_max,
                                     dict(cfg["caer"], dropout=.5))
    assert w.shape == (B, L, M.N, 1) and dropped.any() and (~dropped).any()
    assert torch.allclose(w[~dropped].mean((1, 2, 3)), torch.ones(int((~dropped).sum()), device=DEV), atol=1e-5)
    assert (w[~dropped] >= .1 - 1e-6).all() and torch.equal(w[dropped], torch.ones_like(w[dropped]))


def test_credit_reads_the_capped_record(setup):
    """The eye's credit staging receives the training pass's capped reads, not the clean record's."""
    cfg, model, chunks = setup
    seen = {}
    state = {"raw": torch.randn(2, M.N, model.record.dim, device=DEV) * .1, "capped": torch.randn(2, M.N, model.record.dim, device=DEV) * .1}
    original = CE.weighted_loss

    def spy(den, x0, prev_action, memory, *a):
        seen["reads"] = memory[1]
        return original(den, x0, prev_action, memory, *a)
    try:
        M.shortcut_loss, CE.weighted_loss = CE.shortcut_loss, spy
        out = run(CE.p1_losses, model, cfg, chunks[1], state, 5, [False, False],
                  gaze_credit=lambda x0, pa, memory, fix, run_: seen.update(staged=memory[1]))
    finally:
        M.shortcut_loss, CE.weighted_loss = CE.ORIGINAL["shortcut_loss"], original
    assert torch.equal(seen["staged"], seen["reads"])
    raw = run(CE.ORIGINAL["p1_losses"], model, cfg, chunks[1], state["raw"], 5, [False, False])
    assert torch.equal(out[3]["raw"], raw[3]) and not torch.equal(out[3]["capped"], raw[3])


@torch.no_grad()
def test_rollout_at_zero_cap_is_saccades(setup):
    """The patched rollout with c = 0 and equal records gives saccade's looks, probabilities and audited features; with
    c = 1/16 its looks are drawn from features read off the capped record."""
    cfg, model, chunks = setup
    eps = D.load_split(cfg)["train"][:64]
    chunk = D.Streams(eps, 16, 8, seed=11, targets_offsets=D.frame_offsets(eps)).next(64)
    head = GR.Head(2 * model.denoiser.W).to(DEV)
    torch.nn.init.normal_(head.net[-1].weight, 0, .5)
    width = 2 * model.denoiser.W
    roll = GR.Rollout(model, head.eval(), torch.zeros(width, device=DEV), torch.ones(width, device=DEV),
                      torch.full((), .125, device=DEV), torch.full((), .8, device=DEV), 32, True)
    data = {k: torch.as_tensor(chunk[k], device=DEV) for k in ("frames", "prev_action", "first", "valid", "reward", "terminated", "action")}
    carry, belief = model.belief.initial(16, DEV), torch.zeros(16, 9, cfg["belief"]["width"], device=DEV)
    state = torch.randn(16, M.N, model.record.dim, device=DEV) * .1
    u = torch.rand(16, 64, device=DEV, dtype=torch.float64, generator=torch.Generator(device=DEV).manual_seed(3))
    empty = lambda: Credit(chunk, np.empty((0, 2), int), 1, DEV)
    native = CE.ORIGINAL["rollout"](roll, data, 8, carry, belief, state, u, 7, 21, empty())
    try:
        GR.Rollout.cap = 0.0
        ours = CE.rollout_call(roll, data, 8, carry, belief, {"raw": state, "capped": state.clone()}, u, 7, 21, empty())
        GR.Rollout.cap = 1 / 16
        capped = CE.rollout_call(roll, data, 8, carry, belief, {"raw": state, "capped": state.clone()}, u, 7, 21, empty())
    finally:
        del GR.Rollout.cap
    assert torch.equal(native[0], ours[0]) and torch.equal(native[1], ours[1])
    assert not torch.equal(native[1], capped[1])
