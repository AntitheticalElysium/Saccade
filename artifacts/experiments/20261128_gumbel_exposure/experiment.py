"""Frozen-world test of whether G1 teaches the existing Gumbel scorer given exposure."""
import argparse
import importlib
import inspect
import json
import os
from pathlib import Path
import textwrap
import time

import numpy as np
import torch
from torch.nn import functional as F

GP = importlib.import_module("artifacts.experiments.20261127_cache_free.gumbel_patch")
A, C = GP.GR.A, GP.C
DEVICE = GP.DEV
OUT = Path(__file__).resolve().parent / "run"
BASE = GP.OUT / "model_1000.pt"
READ_PREFIXES = ("mem_q", "mem_kv", "mem_rel", "mem_place", "mem_score", "history_")
SEED = 281132
LEVELS = (0, 2, 4, 6)


def prepare_witness(selector, scores, vals, top, mem, lane, tq, xq, member):
    """Same geometric exposure intervention as the frozen diagnostic. Keep original candidate budget."""
    shown = torch.zeros(scores.shape[:2], dtype=torch.bool, device=DEVICE)
    selector.exposed = shown
    if len(member) != 12:
        return vals, top
    bank = scores.shape[-1]
    frames = bank // GP.NCH
    rel = GP.FR.relations(mem.p)
    cover, _ = GP.GR.SD.cover_of(mem, lane, tq, xq, max(frames, int(tq.max()), 1))
    kind, age = GP.GR.SD.kinds_of(cover, tq)
    needed = (kind == 1) & (age > 4)
    dx = mem.dec(xq)[:, None] - mem.dec(mem.TH[lane, :frames])
    code = (dx / GP.PL.WIDTH).round().long() - rel["lo"]
    inside = (code >= 0).all(-1) & (code < rel["span"]).all(-1)
    coords = torch.minimum(code.clamp_min(0), rel["span"] - 1)
    row = rel["lut"][coords[..., 0], coords[..., 1]]
    cell = rel["cmap"][row.clamp_min(0)].masked_fill(~(inside & (row >= 0))[..., None], -1)
    tokens = selector.tok_of
    cell = cell[:, :, tokens.clamp(0, cell.shape[-1] - 1)]
    cell = cell.masked_fill((tokens < 0) | (tokens >= GP.N), -1)
    nW = rel["nW"]
    cell = torch.where(cell < 0, nW, cell)
    owners = F.pad(member[:, rel["cells"]].long().argmax(0), (0, 1), value=-1)
    is_needed = F.pad(needed, (0, 1)).gather(1, cell.flatten(1)).reshape_as(cell)
    owners = owners[cell]
    patch = torch.arange(GP.NCH, device=DEVICE)
    top, vals = top.clone(), vals.clone()
    for g in range(9):
        hits = ((owners == g) & is_needed).sum(-1).flatten(1)
        served = ((hits.gather(1, top[:, g]) > 0) & vals[:, g].isfinite()).any(-1)
        in_pool = torch.zeros_like(hits, dtype=torch.bool).scatter_(1, top[:, g], True)
        eligible = scores[:, g].isfinite() & ~in_pool
        counts = hits.masked_fill(~eligible, 0)
        most = counts.amax(-1)
        witness = scores[:, g].masked_fill((counts != most[:, None]) | (counts == 0), -torch.inf).argmax(-1)
        donor_slots = (witness // GP.NCH)[:, None] * GP.NCH + patch[None]
        # Match prior ablation's opportunity definition, including a same-donor foil.
        foil = ((hits.gather(1, donor_slots) == 0) & eligible.gather(1, donor_slots) & (patch < GP.NCH - 1)).any(-1)
        use = ~served & (most > 0) & foil & vals[:, g, -1].isfinite()
        shown[:, g] = use
        if not getattr(selector, "replay_without_exposure", False):
            top[:, g, -1] = torch.where(use, witness, top[:, g, -1])
        vals[:, g, -1] = scores[:, g].gather(1, top[:, g, -1:])[:, 0]
    return vals, top


def patch_selector(original):
    code = textwrap.dedent(inspect.getsource(original))
    before = "    okc = torch.isfinite(val)"
    code = code.replace(before, """
    val, top = prepare_witness(self, S, val, top, mem, lane, tq, flat['xq'].float(), member)
""" + before)
    before = "    out.update({k: v.reshape"
    code = code.replace(before, "    new['witness'] = self.exposed\n" + before)
    scope = dict(vars(GP), prepare_witness=prepare_witness)
    exec(compile(code, __file__, "exec"), scope)
    return scope["expand"]


def patch_read(original):
    """Expose the existing read's score and cache-free stack, without changing its arithmetic."""
    code = inspect.getsource(original)
    before = "                ok = pin['c_ok']"
    assert code.count(before) == 1
    code = code.replace(before, before + "\n                stash['train_scores'] = s")
    before = "    den.gp_read = read"
    assert code.count(before) == 1
    code = code.replace(before, before + "\n    den.probe_stack = spatial_stack")
    scope = dict(vars(GP))
    exec(compile(code, __file__, "exec"), scope)
    return scope["install"]


def detached(data):
    if isinstance(data, dict):
        return {k: detached(v) for k, v in data.items()}
    if isinstance(data, (tuple, list)):
        return tuple(detached(x) for x in data)
    return data.detach().cpu().contiguous()


def merge(blocks):
    if isinstance(blocks[0], dict):
        return {k: merge([b[k] for b in blocks]) for k in blocks[0]}
    if isinstance(blocks[0], tuple):
        return tuple(merge(list(b)) for b in zip(*blocks))
    return torch.cat(blocks)


def capture(split, chunks, without_exposure=False):
    """Collect offers once. Each cached row contains one independent denoiser frame."""
    stash = {}
    GP.Selector.expand = patch_selector(GP.Selector.expand)
    GP.install = patch_read(GP.install)
    undo = GP.audit_patch(stash, BASE, True)
    code = inspect.getsource(A.audit)
    code = code.replace("src=src[:a]+'''    episodes = [e for e in split['dev'] if e.T >= 256]",
                        "src=src[:a]+'''    episodes = [e for e in split['" + split + "'] if e.T >= 256]")
    if split == "train":
        code = code.replace("default_rng(66211)", "default_rng(118322)")
        code = code.replace("size=48", "size=192")
        code = code.replace("PARTS=parts_from_dev", "PARTS=PR.label_positions")
    old = "p,g,v,trace=forward(xw,noise,s,q,aux,mode,swap)"
    assert code.count(old) == 1
    code = code.replace(old, "p,g,v,trace=capture_batch(xw,noise,s,q,aux,eps,times,masks['archived_return'])")
    old = "    ns['summarise']=save"
    code = code.replace(old, old + "\n    ns['capture_batch']=capture_batch")
    batches = []
    clock = time.monotonic()

    @torch.no_grad()
    def capture_batch(xw, noise, s, pin, aux, eps, times, archive):
        assert s in LEVELS, s
        count = len(eps)
        placeholder = (torch.zeros(count, GP.N), torch.zeros(count), torch.zeros(count), None)
        den, cfg = stash["den"], stash["cfg"]
        # DEV also uses this same fixed opportunity stratum. The publication-wide
        # result is measured separately using the full original unassisted audit.
        wanted = torch.as_tensor(archive.any(-1), device=DEVICE).nonzero().flatten()
        for rows in wanted.split(24):
            if not len(rows):
                continue
            pa, mem, fx, ep, va, mot = aux
            last = lambda v: v[rows, -1:]
            target = tuple(last(v) for v in xw)
            latent = tuple((1 - s / den.k_max) * last(v) + s / den.k_max * p for v, p in zip(noise, target))
            prefix = {key: last(v) for key, v in pin.items() if key != "memcell"}
            fix = last(fx)
            idx = torch.cat((torch.arange(GP.N, device=DEVICE).expand(len(rows), 1, -1), GP.M.window(fix),
                             torch.full((len(rows), 1, 1), C.LIGHT, device=DEVICE, dtype=torch.long)), dim=-1)
            signal = torch.full_like(last(pa), s)
            cond_code = GP.M.shortcut_code(signal, torch.full_like(signal, den.k_max.bit_length() - 1), den.k_max)
            den.motion_input = last(mot)
            with GP.TR.autocast(DEVICE, cfg):
                tok, ang = GP.M.Denoiser.embed(den, latent, tuple(map(last, mem)), fix)
                cond = den.conds((cond_code, cond_code), last(pa))
                selector = stash["selector"]
                selector.replay_without_exposure = without_exposure
                grown = selector.expand(tok[:, :, :GP.GR.NQ], prefix, idx)
            included = grown["witness"].any(-1).squeeze(1)
            if not included.any():
                continue
            # Avoid storing expendable noise draws; recreate them independently per update.
            grown.pop("c_gumbel")
            grown["content"] = grown["content"].half()
            r = rows.cpu()[included.cpu()].numpy()
            batches.append(detached({
                "tok": tok[included], "ang": ang[included], "cond": tuple(v[included] for v in cond),
                "target": tuple(v[included] for v in target), "idx": idx[included],
                "pin": {k: v[included] for k, v in grown.items() if k not in ("frames", "fok")},
                "archive": archive[r], "ramp": torch.full((len(r),), cfg["edm"]["shortcut"]["ramp"][0] * s / den.k_max + cfg["edm"]["shortcut"]["ramp"][1]),
                "ep": torch.as_tensor(eps[r].copy()), "time": torch.as_tensor(times[r].copy()),
                "level": torch.full((len(r),), s),
            }))
        return placeholder

    # Retain the loaded training recipe for the exact autocast mode.
    patched = C.load

    def loader(*args, **kw):
        output = patched(*args, **kw)
        stash["cfg"] = output[1]
        return output

    C.load = loader
    label = split + ("_control" if without_exposure else "")
    scope = dict(vars(A), capture_batch=capture_batch)
    try:
        exec(compile(code, __file__, "exec"), scope)
        scope["audit"]("c", BASE, "capture_" + label, chunks=chunks, reserve=2, total=2)
    finally:
        undo()
    merged = merge(batches)
    torch.save(merged, OUT / f"replay_{label}.pt")
    print("REPLAY", label, "rows", len(merged["ep"]), "episodes", len(merged["ep"].unique()),
          "offers", int(merged["pin"]["witness"].sum()), "seconds", round(time.monotonic() - clock), flush=True)


def select(data, index):
    if isinstance(data, dict):
        return {k: select(v, index) for k, v in data.items()}
    if isinstance(data, tuple):
        return tuple(select(v, index) for v in data)
    return data[index].to(DEVICE)


def replay(den, stash, batch, cfg, soft, noise):
    """Exactly the fine-tune's reader and denoiser on the cached flow target."""
    den.train(soft)
    pin = dict(batch["pin"])
    if soft:
        dims = (*pin["c_ok"].shape[:-1], GP.KEEP, GP.POOL)
        u = torch.rand(dims, device=DEVICE, generator=noise).clamp(1e-7, 1 - 1e-7)
        pin["c_gumbel"] = -(-u.log()).log()
    with GP.TR.autocast(DEVICE, cfg):
        tok = batch["tok"]
        read = den.gp_read(tok[:, :, :GP.GR.NQ], pin, batch["idx"])
        z = torch.cat((tok[:, :, :GP.GR.NQ] + read, tok[:, :, GP.GR.NQ:]), dim=2)
        out = den.head(den.probe_stack(z, batch["cond"], batch["ang"]), batch["cond"])
    terms = tuple((a.float() - b.float()).square() for a, b in zip(out, batch["target"]))
    full = sum(t.flatten(1).sum(-1) for t in terms)
    arch_loss = (terms[0][:, 0].sum(-1)[:, den.mem_cells] * batch["archive"]).sum(-1)
    loss = (batch["ramp"] * full).mean() / sum(t[0].numel() for t in terms)
    return loss, full, arch_loss, stash["train_scores"]


@torch.no_grad()
def audit_replay(den, stash, dataset, cfg, noise, batch_size=16):
    keys = ("ep", "time", "level")
    out = {k: dataset[k] for k in keys}
    logs = []
    for ids in torch.arange(len(dataset["ep"])).split(batch_size):
        batch = select(dataset, ids)
        _, full, arc, logits = replay(den, stash, batch, cfg, False, noise)
        logits = logits.masked_fill(~batch["pin"]["c_ok"], -torch.inf)
        witness = batch["pin"]["witness"]
        rank = 1 + (logits[..., :-1] > logits[..., -1:]).sum(-1)
        top = logits.topk(GP.KEEP, dim=-1).indices
        logs.append(detached({
            "full": full * batch["ramp"], "archive": arc * batch["ramp"],
            "offers": witness.flatten(1).sum(1), "retained": (witness & (top == GP.POOL-1).any(-1)).flatten(1).sum(1),
            "rank_sum": (rank * witness).flatten(1).sum(1),
        }))
    out.update(merge(logs))
    return out


def optimize(arm, updates, lr, seed):
    torch.manual_seed(SEED)
    stash = {}
    GP.install = patch_read(GP.install)
    model, cfg, _ = GP.patched_load(stash, BASE, False)()
    den = model.denoiser
    den.checkpoint = False
    params = []
    for name, parameter in den.named_parameters():
        if name.startswith(READ_PREFIXES):
            parameter.requires_grad_(True)
            params.append(parameter)
    print("PARAMETERS", sum(x.numel() for x in params), flush=True)
    datasets = {key: torch.load(OUT / f"replay_{split}.pt", map_location="cpu", weights_only=True, mmap=True)
                for key, split in (("train", "train_control" if arm == "g1_control" else "train"), ("dev", "dev"))}
    if arm == "g1_control":
        exposed = torch.load(OUT / "replay_train.pt", weights_only=True, map_location="cpu", mmap=True)
        for key in ("ep", "time", "level"):
            assert torch.equal(exposed[key], datasets["train"][key]), key
        assert torch.equal(exposed["pin"]["witness"], datasets["train"]["pin"]["witness"])
        for key in ("tok", "idx", "ramp", "archive"):
            assert torch.equal(exposed[key], datasets["train"][key]), key
        witness = exposed["pin"]["witness"]
        for key in ("c_age", "c_cell", "c_content", "c_tokok"):
            a, b = exposed["pin"][key], datasets["train"]["pin"][key]
            # Only the final candidate in exposed groups is allowed to differ.
            before_last = (slice(None), slice(None), slice(None), slice(None, -1))
            assert torch.equal(a[before_last], b[before_last]), key
        assert (exposed["pin"]["c_fth"][..., -1, :][witness] !=
                datasets["train"]["pin"]["c_fth"][..., -1, :][witness]).any()
    else:
        exposed = datasets["train"]
    train = datasets["train"]
    order = torch.Generator().manual_seed(seed)
    noise = torch.Generator(device=DEVICE).manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    label = f"{arm}_{seed}" if updates == 192 else f"{arm}_{seed}_u{updates}"
    monitor = []
    start = time.monotonic()
    for step in range(updates + 1):
        if step in (0, 32, 64, 128, 192, 384, updates):
            # Fixed train subset for an in-sample measure without a large evaluation each time.
            torch.save(audit_replay(den, stash, datasets["dev"], cfg, noise), OUT / f"{label}_dev_{step}.pt")
            audit_train = audit_replay(den, stash, subset(exposed, slice(0, 256)), cfg, noise)
            torch.save(audit_train, OUT / f"{label}_train_{step}.pt")
            print("CHECK", step, "train retained", int(audit_train["retained"].sum()), "/", int(audit_train["offers"].sum()), flush=True)
        if step == updates:
            break
        index = torch.randint(len(train["ep"]), (16,), generator=order)
        batch = select(train, index)
        opt.zero_grad(set_to_none=True)
        prediction, _, _, s = replay(den, stash, batch, cfg, True, noise)
        witness = batch["pin"]["witness"]
        score_grad = None
        if arm == "g1" and (step + 1) % 16 == 0:
            derivative = torch.autograd.grad(prediction, s, retain_graph=True)[0][..., -1][witness]
            score_grad = {"mean_witness_score_gradient": float(derivative.mean()),
                          "witness_fraction_gradient_promotes": float((derivative < 0).float().mean()),
                          "witness_relaxed_mask_mean": float(stash["logm"][..., -1][witness].exp().mean())}
        s = s[witness]
        # Control only. Unit-temperature labels let this arm reveal whether the
        # current scoring features can learn the diagnostic patch identity.
        supervise = F.cross_entropy(s, torch.full((len(s),), GP.POOL-1, device=DEVICE, dtype=torch.long))
        (supervise if arm == "ce" else prediction).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 16 == 0:
            monitor.append({"update": step + 1, "g1": float(prediction.detach()), "ce": float(supervise.detach()),
                            "gradient_norm": float(norm), **(score_grad or {})})
            print("TRAIN", monitor[-1], flush=True)
    # Preserve the original checkpoint metadata to evaluate via the original route.
    model.eval()
    torch.save({"model": model.state_dict(), "calib": torch.load(BASE, map_location="cpu", weights_only=False)["calib"]},
               OUT / f"{label}.pt")
    (OUT / f"{label}_train.json").write_text(json.dumps(monitor, indent=2))
    print("FINISHED", label, "seconds", round(time.monotonic() - start), flush=True)


def subset(data, index):
    if isinstance(data, dict):
        return {k: subset(v, index) for k, v in data.items()}
    if isinstance(data, tuple):
        return tuple(subset(v, index) for v in data)
    return data[index]


def deploy(name):
    """Run the original hard proposer. Count only verifiable archive needs at the target."""
    code = textwrap.dedent(inspect.getsource(GP.Selector.expand))
    key = next(line for line in code.splitlines() if "st['diag_last'] = {'own':" in line)
    pad = key[:len(key)-len(key.lstrip())]
    code = code.replace(key, textwrap.indent("""kind, age = GR.SD.kinds_of(cov, tq)
archive = (kind == 1) & (age > 4)
""", pad) + key)
    code = code.replace("& ~rec[:, None, None]", "& archive[:, None, None]")
    code = code.replace("gw[None] & ~rec[:, None]", "gw[None] & archive[:, None]")
    scope = dict(vars(GP))
    exec(compile(code, __file__, "exec"), scope)
    GP.Selector.expand = scope["expand"]
    code = inspect.getsource(GP.install)
    key = next(line for line in code.splitlines() if "keep = torch.isfinite(stash['logm'])" in line)
    pad = key[:len(key)-len(key.lstrip())]
    code = code.replace(key, key + "\n" + textwrap.indent("""rows = torch.arange(len(keep), device=DEV) % i.shape[1] == i.shape[1] - 1
keep = keep[rows]
last = {k: v[rows] for k, v in last.items()}""", pad))
    exec(compile(code, __file__, "exec"), scope)
    GP.install = scope["install"]
    stash = {"diag": {}}
    ckpt = BASE if name == "base" else OUT / f"{name}.pt"
    undo = GP.audit_patch(stash, ckpt, True)
    try:
        A.audit("c", ckpt, name + "_unassisted", reserve=2, total=2)
    finally:
        undo()
    (OUT / f"{name}_unassisted_picks.json").write_text(json.dumps(stash["diag"], indent=2))


if __name__ == "__main__":
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1"
    OUT.mkdir(exist_ok=True)
    C.OUT = OUT
    parser = argparse.ArgumentParser()
    mode = parser.add_subparsers(dest="mode", required=True)
    c = mode.add_parser("capture")
    c.add_argument("split", choices=("train", "dev"))
    c.add_argument("chunks", type=int)
    c.add_argument("--without-exposure", action="store_true")
    t = mode.add_parser("fit")
    t.add_argument("arm", choices=("g1", "ce", "g1_control"))
    t.add_argument("--updates", type=int, default=192)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--seed", type=int, default=SEED)
    d = mode.add_parser("deploy")
    d.add_argument("name")
    opts = parser.parse_args()
    if opts.mode == "capture":
        capture(opts.split, opts.chunks, opts.without_exposure)
    elif opts.mode == "fit":
        optimize(opts.arm, opts.updates, opts.lr, opts.seed)
    else:
        deploy(opts.name)
