"""Checkpoint forward/backward and sampler checks; no optimizer steps or model training."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import torch

E = importlib.import_module("artifacts.experiments.20261030_fovea_placement.evaluate")
F = importlib.import_module("artifacts.experiments.20261030_fovea_placement.finetune")
D, M, TR, S = E.D, E.M, E.TR, E.S
OUT = Path(__file__).resolve().parent
torch.set_num_threads(6)
results = {}


def save():
    (OUT / "gpu_checks.json").write_text(json.dumps(results, indent=2) + "\n")


ck = torch.load(F.BASE, weights_only=False, map_location="cpu", mmap=True)
cfg = copy.deepcopy(ck["cfg"])
model = M.M0(cfg).cuda()
model.load_state_dict(ck["model"])
for n, p in model.named_parameters():
    p.requires_grad_(n.startswith("denoiser."))
opt = torch.optim.AdamW(model.param_groups(), lr=cfg["optimizer"]["lr"])
opt.load_state_dict(ck["opt"])
results["optimizer_moments_load"] = True
del opt
split = D.load_split(cfg)
off = D.frame_offsets(split["train"])
place = np.load(F.HERE / "place_train.npy")
targets = np.load(TR.ROOT / cfg["p1"]["out_dir"] / "targets/change_targets.npy", mmap_mode="r")
carry = tuple(M.MambaCarry(*(x.cuda() for x in (c.conv, c.ssm))) for c in ck["carry"])
cache = ck["cache"].cuda()
frozen = {n: t.detach().cpu().clone() for n, t in model.state_dict().items() if not n.startswith("denoiser.")}
results["arm_backward"] = {}
chunks = {}
for arm in ("random", "guided"):
    streams = F.GuidedStreams(split["train"], 16, 8, 1, targets_offsets=off,
                              place=place if arm == "guided" else None)
    streams.load_state(copy.deepcopy(ck["streams"]))
    chunks[arm] = streams.next(16)
changed_rows = np.where((chunks["random"]["fixation"][:, 8:] != chunks["guided"]["fixation"][:, 8:]).any((1, 2)))[0][:2]
assert len(changed_rows), "This check must actually exercise guided fixation changes"
results["guided_fixations_changed_in_test"] = int((chunks["random"]["fixation"][changed_rows, 8:] != chunks["guided"]["fixation"][changed_rows, 8:]).any(-1).sum())
for arm in ("random", "guided"):
    chunk = D.select(chunks[arm], changed_rows)
    torch.set_rng_state(ck["rng"]["cpu"].cpu())
    torch.cuda.set_rng_state(ck["rng"]["cuda"].cpu())
    model.zero_grad(set_to_none=True)
    terms, _, _ = TR.p1_losses(model, chunk, M.carry_rows(carry, changed_rows), cache[changed_rows], targets, cfg)
    terms["g1"].backward()
    connected = [(n, p.grad) for n, p in model.named_parameters() if p.grad is not None]
    assert connected and all(n.startswith("denoiser.") and torch.isfinite(g).all() for n, g in connected)
    assert all(torch.equal(model.state_dict()[n].detach().cpu(), t) for n, t in frozen.items())
    results["arm_backward"][arm] = {"g1": float(terms["g1"].detach()), "parameters_with_grad": len(connected),
                                    "only_denoiser_has_grad": True, "all_finite": True,
                                    "rng_after": torch.cuda.get_rng_state().cpu().tolist()}
    del terms, connected
results["matched_noise_rng"] = results["arm_backward"]["random"].pop("rng_after") == results["arm_backward"]["guided"].pop("rng_after")
model.zero_grad(set_to_none=True)
model.eval()
save()

L = S.first_episodes(dict(np.load(TR.ROOT / "artifacts/eda/s0/s0_dev_labels.npz")), 3)
enc = E.encode_with(model, L, cfg)
ref = S.encode(model, L, cfg)
results["encoding_max_abs_difference"] = {
    k: max(float((a[k].float() - b[k].float()).abs().max()) for a, b in zip(enc, ref))
    for k in ("p", "g", "v", "bp", "fix", "prev_action")}
save()

hm, tm = E.CAT.hud_means(L, enc), E.CAT.table_means(L, enc)
means = E.FC.value_means(L, enc)
ctx = E.CAT.contexts(L, enc, np.random.default_rng(2031))[0]
kind = next(k for k in ("wood", "drink", "sapling", "move") if ctx[k])
rows = ctx[kind][:2]
gen = lambda: torch.Generator(device="cuda").manual_seed(2233)
a = E.CAT.run(model, enc, L, rows, kind, hm, tm, cfg, gen(), heun=False, keep=False)
b = E.CAT.run(model, enc, L, rows, kind, hm, tm, cfg, gen(), heun=False, keep=True)
assert all(np.array_equal(a[k], b[k]) for k in a)
results["catalogue_keep_parity"] = {"kind": kind, "rows": len(rows), "identical_old_outputs": True}
fc = E.FC.contexts(L, enc, np.random.default_rng(2029))
rows = fc["random"][:2]
a = E.FC.run(model, enc, rows, means, cfg, gen(), keep=False)
b = E.FC.run(model, enc, rows, means, cfg, gen(), keep=True)
assert all(np.array_equal(a[k], b[k]) for k in a)
results["field_keep_parity"] = {"rows": len(rows), "identical_old_outputs": True}
save()
before = torch.cuda.get_rng_state().clone()
mon = TR.monitor(model, cfg, split["monitor"], n_windows=2)
results["monitor_preserves_cuda_rng"] = torch.equal(before, torch.cuda.get_rng_state())
results["monitor_g1"] = mon["g1"]
results["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
save()
print(json.dumps(results, indent=2), flush=True)
