"""CPU source/contract audit; no model training and no GPU access.

This checks implementations and information paths, not learned-model quality.
Run with CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 .venv/bin/python -m
artifacts.experiments.20261101_factorised_review.checks
"""
import copy
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from saccade import model as M, train as TR

HERE = Path(__file__).resolve().parent
FILES = (
    "saccade/model.py", "saccade/train.py", "saccade/eval/s1.py",
    "saccade/tests/test_m0.py", "saccade/m0.yaml",
    "artifacts/experiments/20261101_factorised_denoiser/checks.py",
    "artifacts/experiments/20261031_learned_fixation_sweep/selection.py",
    "artifacts/experiments/20261031_learned_fixation_sweep/TEACHING.md",
)


def nonzero(den):
    for b in den.blocks:
        torch.nn.init.normal_(b.mod.weight, std=.02)
    torch.nn.init.normal_(den.final_mod.weight, std=.02)
    for o in den.out:
        torch.nn.init.normal_(o.weight, std=.02)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(27)
    cfg = TR.load_cfg()
    manifest = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "sources": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in FILES}}
    out = {"scope": "CPU mechanical checks; not a learned-model experiment", "manifest": manifest}
    # Real denoiser dimensions, smaller batch/time only. Load the exact pre-change module.
    old_src = subprocess.check_output(["git", "show", "60b98881:saccade/model.py"], text=True)
    with tempfile.TemporaryDirectory(prefix="saccade_factorised_review_") as td:
        path = Path(td) / "old_model.py"
        path.write_text(old_src)
        spec = importlib.util.spec_from_file_location("factor_review_old", path)
        old = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = old
        spec.loader.exec_module(old)
        den0 = old.Denoiser(cfg).eval()
        nonzero(den0)
        den = M.Denoiser(cfg).eval()
        den.load_state_dict(den0.state_dict())
        B, T = 1, 6
        dims = [(81, 16), (9, 64), (8,)]
        x = tuple(torch.randn(B, T, *d) for d in dims)
        mem = torch.randn(B, T, den.K, den.W)
        act = torch.randint(0, cfg["data"]["actions"], (B, T))
        fix = torch.randint(1, 8, (B, T, 2))
        ep, valid = torch.zeros(B, T, dtype=torch.long), torch.ones(B, T, dtype=torch.bool)
        sg = torch.rand(B, T) * 3 + .01
        noise = tuple(torch.randn_like(z) for z in x)
        ld = M.denoise_loss(den, x, sg, act, mem, fix, ep, valid, noise=noise).mean()
        lo = old.denoise_loss(den0, x, sg, act, mem, fix, ep, valid, noise=noise).mean()
        ld.backward(); lo.backward()
        max_grad = max(float((p.grad - q.grad).abs().max()) for p, q in zip(den.parameters(), den0.parameters())
                       if p.grad is not None and q.grad is not None)
        out["disabled_vs_60b98881"] = {"loss_equal": torch.equal(ld, lo), "max_gradient_difference": max_grad,
                                         "state_dict_keys_equal": den.state_dict().keys() == den0.state_dict().keys()}
        assert torch.equal(ld, lo) and max_grad == 0
        del den0

    cfgf = copy.deepcopy(cfg)
    cfgf["denoiser"]["factorised"] = True
    cfgf["edm"]["sampler"]["glimpse_conditioning_sigma"] = .1
    den.factorised = True
    den.zero_grad(set_to_none=True)
    # Direct gradient paths at nonzero weights, including real historical attention.
    xx = tuple(z.detach().requires_grad_() for z in x)
    mm = mem.detach().requires_grad_()
    a = den(xx, (sg.log() / 4, (sg * 2).log() / 4), act, mm, fix, ep, valid)
    grads = torch.autograd.grad(a[0].square().mean() + a[2].square().mean(), (*xx, mm), allow_unused=True)
    norms = [0. if g is None else float(g.abs().max()) for g in grads]
    assert norms[1] == 0 and norms[3] > 0
    out["physical_gradient_paths"] = dict(zip(("periphery", "glimpse", "lighting", "memory"), norms))
    # Activation checkpointing must preserve the independent noise groups and backward.
    vals, gs = [], []
    for checkpoint in (False, True):
        den.train(); den.checkpoint = checkpoint; den.zero_grad(set_to_none=True)
        loss = M.denoise_loss(den, x, (sg, sg * 2), act, mem, fix, ep, valid, noise=noise).mean()
        loss.backward()
        vals.append(loss.detach()); gs.append({n: p.grad.clone() for n, p in den.named_parameters() if p.grad is not None})
    diff = max(float((gs[0][n] - gs[1][n]).abs().max()) for n in gs[0])
    assert torch.equal(*vals) and diff == 0
    out["activation_checkpointing"] = {"loss_equal": True, "max_gradient_difference": diff}
    del gs
    den.eval(); den.checkpoint = False
    # Full cascade and nonempty context: all 49 legal fixations, common random draws.
    cache, gen = den.new_cache(), torch.Generator().manual_seed(31)
    sl = lambda t, j=0: t[:, j:j + 1]
    with torch.no_grad():
        for j in range(T):
            cache = M.context_pass(den, tuple(sl(z, j) for z in x), sl(act, j), sl(mem, j), sl(fix, j), cache, cfgf, gen)
        before = [(k.clone(), v.clone()) for k, v in cache["kv"]]
        draws = []
        for r in range(1, 8):
            for c in range(1, 8):
                draws.append(M.sample(den, dims, sl(act), sl(mem), torch.tensor([[[r, c]]]), cache, cfgf,
                                      torch.Generator().manual_seed(11)))
        peq = sum(torch.equal(z[0], draws[0][0]) for z in draws)
        veq = sum(torch.equal(z[2], draws[0][2]) for z in draws)
        assert peq == veq == 49
        assert cache["t"] == T and all(torch.equal(a, b) and torch.equal(c, d)
                                      for (a, c), (b, d) in zip(before, cache["kv"]))
        # Capture the ACTUAL inputs seen by the callback and the stage-2 conditional.
        orig, rec = M.denoised, {"calls": 0, "choose_calls": 0}
        def trace(*args, **kwargs):
            rec["calls"] += 1
            if isinstance(args[2], tuple) and "conditional_p" not in rec:
                rec["conditional_p"], rec["conditional_v"] = args[1][0].clone(), args[1][2].clone()
            return orig(*args, **kwargs)
        def choose(p, v):
            rec["choose_calls"] += 1
            rec["chooser_p"], rec["chooser_v"] = p.clone(), v.clone()
            return torch.tensor([[[4, 4]]])
        M.denoised = trace
        try:
            frame, chosen = M.sample(den, dims, sl(act), sl(mem), sl(fix), cache, cfgf,
                                     torch.Generator().manual_seed(11), choose=choose)
        finally:
            M.denoised = orig
        dp = float((rec["conditional_p"] - rec["chooser_p"]).abs().max())
        dv = float((rec["conditional_v"] - rec["chooser_v"]).abs().max())
        out["cascade"] = {"all49_physical_equal": peq == veq == 49, "cache_unchanged": True,
                           "denoised_calls": rec["calls"], "choose_calls": rec["choose_calls"],
                           "chooser_vs_conditional_input_max_difference": {"p": dp, "v": dv}}
        assert rec["calls"] == 6 and rec["choose_calls"] == 1
        # This is a finding, not a pass requirement for a uniform-gaze run.
        out["chooser_contract_mismatch_present"] = dp > 0 or dv > 0
        # S1's actual batched sampler still bypasses the cascade. Lightweight fake heads
        # isolate this dispatch property without requiring any trained Mamba or CUDA.
        from saccade.eval import s1 as S
        class Belief:
            def memory(self, b): return b.new_zeros(*b.shape[:-1], den.K, den.W)
            def percept_embed(self, p): return p.v
        class Outcome:
            def features(self, bp, emb): return emb
            def sample_reward(self, h, gen): return h.new_zeros(h.shape[0])
            def cont_logit(self, h, r): return h.new_zeros(h.shape[0])
        class Model:
            denoiser, belief, outcome = den, Belief(), Outcome()
        enc = [dict(p=x[0][0], g=x[1][0], v=x[2][0], fix=fix[0], bp=mem.new_zeros(T, cfg["belief"]["width"]),
                    prev_action=act[0])]
        count, orig_cascade, old_dev = {"cascade": 0}, M._cascade, S.DEV
        def spy(*args, **kwargs):
            count["cascade"] += 1
            return orig_cascade(*args, **kwargs)
        M._cascade, S.DEV = spy, torch.device("cpu")
        try:
            S.one_step(Model(), enc, cfgf, 2, np.random.default_rng(1))
        finally:
            M._cascade, S.DEV = orig_cascade, old_dev
        out["s1_one_step_cascade_calls"] = count["cascade"]
    # Native saturated-pixel likelihood: deterministic target, fixed wrong mean.
    l = []
    for s in (.01, .1, 1., 10., 100.):
        nll = float(M.pixel_nll(torch.tensor([.9]), torch.tensor([math.log(s)]), torch.tensor([255], dtype=torch.uint8))[0])
        l.append({"s": s, "nll": nll, "unbounded_parent_variance": math.pi ** 2 / 3 * s ** 2})
    assert all(a["nll"] > b["nll"] for a, b in zip(l, l[1:]))
    out["native_saturated_mean_scale_counterexample"] = {"target": 255, "fixed_mean": .9, "true_stochastic_variance": 0,
                                                          "values": l, "limit_nll": math.log(2)}
    # Verify Claude's exact-variance diagnostic, using the actual helper AST, against
    # direct native 256-bin likelihood enumeration. No data collection or training.
    source = Path(FILES[6]).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "floor_detail")
    mus = torch.tensor([-2., -1., -.9, 0., .9, 1., 2., 0.])
    scales = torch.tensor([.1, .1, .3, 1., .3, .1, .1, .001])
    pixels = torch.tensor([0, 0, 0, 127, 255, 255, 255, 128], dtype=torch.uint8)
    def fake_outputs(tsp, pixd, X, idx, w, mode):
        shape = (-1, 1, 1, 1)
        return mus[idx].reshape(shape), scales[idx].log().reshape(shape), pixels[idx].reshape(shape)
    ns = dict(torch=torch, math=math, DEV=torch.device("cpu"), TR=TR, outputs=fake_outputs)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<actual floor_detail>", "exec"), ns)
    got = ns["floor_detail"](None, None, None, torch.arange(len(mus)), "sr", cfg)[:, 0, 2].double()
    exact = []
    yy = torch.arange(256, dtype=torch.uint8)
    values = yy.double() / 127.5 - 1
    for mu, sc in zip(mus, scales):
        probs = (-M.pixel_nll(mu.expand(256), sc.log().expand(256), yy).double()).exp()
        exact.append((probs * values.square()).sum() - (probs * values).sum().square())
    diff = float((got - torch.stack(exact)).abs().max())
    assert diff < 1e-6
    out["h3_exact_variance_diagnostic"] = {"cases": len(mus), "max_difference_vs_native_bin_enumeration": diff,
                                           "scope": "diagnostic arithmetic only; not proof of irreducible noise"}
    out["source_unchanged"] = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in manifest["sources"].items())
    (HERE / "checks.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
