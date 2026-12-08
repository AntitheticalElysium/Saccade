"""Matched predictive-eye distillation at the first temporal boundary."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
V = importlib.import_module("artifacts.experiments.20261204_eye_overhead.early")
T, B, F, R = V.T, V.B, V.F, V.R
M, D, C, TR, DEV = V.M, V.D, V.C, V.TR, V.DEV
OUT = Path(__file__).resolve().parent / "run"
ARMS = ("d1", "d2", "d3", "d4", "d4_empty", "d2_prev")
DEEP = ("d5_empty", "d6_empty", "d7_empty", "d8_empty")


def local(den, tokens):
    return R.read_tokens(den.final_norm(tokens)[:, 0, :M.N])


def belief(local_field, memory):
    return memory[0].mean(2).expand(-1, local_field.shape[1], -1)


def prefix(den, x, code, prev, memory, fix, depth, cache=None, counts=None, all_fields=False, layout=False):
    tokens, angle = den.embed(x, memory, fix)
    cond = den.cond(code, prev)
    empty = dict(t=0, kv=[(None, None)])
    cache = empty if cache is None else cache
    angle_t = torch.ones_like(angle[:, :, 0, :1]) * cache["t"] * den.f_time
    fields, projections, n_temporal = [], [], 0
    with R.lane_attention(den, cache, counts, True):
        for j, block in enumerate(den.blocks[:depth]):
            saved = tokens
            if block.temporal:
                tokens, kv = block(tokens, cond, angle_t, None, cache["kv"][n_temporal], den.phys)
                n_temporal += 1
            else:
                tokens, kv = block(tokens, cond, angle, None, None, den.phys)
            projections.append(saved if layout else kv)
            if all_fields or j == depth - 1:
                fields.append(local(den, tokens))
    return fields, projections


def cache_write(den, g, code, prev, fix, position, projected):
    """Update only the real fine K/V. The three spatial physical K/V are reused."""
    cells = M.window(fix)
    fine = den.inp[1](g) + den.pos[cells] + den.kind[1]
    angle = torch.cat(((cells % M.GRID)[..., None] * den.f_space,
                       (cells // M.GRID)[..., None] * den.f_space), -1)
    cond = den.cond(code, prev)
    for block, kv in zip(den.blocks[:3], projected):
        fine = block(fine, cond, angle, pkv=kv)[0]
    block = den.blocks[3]
    shift, scale = block.mod(torch.nn.functional.silu(cond)).unsqueeze(2).chunk(6, -1)[:2]
    hidden = block.n1(fine) * (1 + scale) + shift
    angle_t = torch.ones((*g.shape[:2], 1, 1), device=g.device) * position * den.f_time
    _, key, value = block.attn.project(hidden, angle_t.expand(-1, -1, M.G, -1))
    return tuple(torch.cat((base[..., :M.N, :], sharp, base[..., M.N+M.G:, :]), -2)
                 for base, sharp in zip(projected[3], (key, value)))


def previous(den, local_field, fine, fix):
    """Cache one shallow field and the actual observed crop in screen coordinates."""
    fine_tokens = den.inp[1](fine)
    cells = M.window(fix).expand_as(fine_tokens[..., 0])
    index = cells[..., None].expand_as(fine_tokens)
    canvas = fine_tokens.new_zeros(len(fine), 1, M.N, den.W).scatter(2, index, fine_tokens)
    return torch.cat((local_field, R.read_tokens(canvas[:, 0])), -1)


def features(local_field, memory, old=None):
    result = torch.cat((local_field, belief(local_field, memory)), -1)
    return result if old is None else torch.cat((result, old), -1)


@torch.no_grad()
def capture(split, smoke=False, deep=False):
    torch.set_num_threads(2)
    model, cfg, _ = B.load()
    eps, rows, looks = B.panel(cfg, split)
    original = np.load(B.OUT / f"{split}.npz")
    np.testing.assert_array_equal(rows, original["rows"])
    np.testing.assert_array_equal(original["sources"], [(e.shard, e.slot) for e in eps])
    if smoke:
        rows = rows[rows[:, 0] < 4]
        eps = eps[:4]
    den = model.denoiser
    arms = DEEP if deep else ARMS
    out = {arm: np.empty((len(rows), 49, den.W * (7 if arm == "d2_prev" else 3)), np.float16)
           for arm in arms}
    ctx = cfg["edm"]["shortcut"]["context_signal"]
    tau = ctx / den.k_max
    code = M.shortcut_code(ctx, den.k_max.bit_length() - 1, den.k_max)
    for a in range(0, len(eps), 4):
        ids = list(range(a, min(a + 4, len(eps))))
        sub = np.flatnonzero(np.isin(rows[:, 0], ids))
        end = int(rows[sub, 1].max() + 2)
        tape = D.gather(eps, [[(e, e + 1, t, *looks[e, t]) for t in range(end)] for e in ids])
        data = TR.tensors(tape, DEV)
        with TR.autocast(DEV, cfg):
            obs, rin, _, _, past, _ = B.observations(model, data)
            for t in sorted(set(rows[sub, 1])):
                ix = sub[rows[sub, 1] == t]
                at = torch.as_tensor(rows[ix, 0] - a, device=DEV)
                gen = torch.Generator(device=DEV).manual_seed(int(120499 + a * B.LENGTH + t))

                def noisy(y):
                    return y * tau + torch.randn(y.shape, device=DEV, generator=gen) * (1 - tau)

                def take(z):
                    return z[at, t - 8:t]

                hist = tuple(noisy(take(z)) for z in obs.parts())
                history_code = torch.full((len(at), 8), code, device=DEV)
                ha, hm, hf = take(data["prev_action"]), (take(past), take(rin)), take(obs.fix)
                p, v = (noisy(z[at, t, None]) for z in (obs.p, obs.v))
                g = noisy(torch.zeros_like(obs.g[at, t, None]))
                x = p, g, v
                cc = history_code[:, :1]
                pa = data["prev_action"][at, t, None]
                mm = past[at, t, None], rin[at, t, None]
                fix = obs.fix[at, t, None]
                if deep:
                    blank=dict(t=8,kv=[(None,None),(None,None)])
                    taps,_=prefix(den,x,cc,pa,mm,fix,8,blank,all_fields=True)
                    for name,value in zip(arms,taps[4:]):
                        out[name][ix]=features(value,mm).half().cpu().numpy()
                    continue
                cache = B.RC.prefix_cache(den, hist, history_code, ha, hm, hf)
                fields, projected = prefix(den, x, cc, pa, mm, fix, 4, cache, all_fields=True)
                blank = dict(t=cache["t"], kv=[(None, None)])
                no_history = prefix(den, x, cc, pa, mm, fix, 4, blank)[0][0]
                old_local = prefix(den, tuple(q[:, -1:] for q in hist), cc, ha[:, -1:],
                                   tuple(q[:, -1:] for q in hm), hf[:, -1:], 2)[0][0]
                prior = previous(den, old_local, obs.g[at, t-1, None], hf[:, -1:])
                vals = [features(z, mm) for z in (*fields, no_history)] + [features(fields[1], mm, prior)]
                if smoke:
                    alt = prefix(den, (p, g + 3, v), cc, pa, mm, fix, 4, cache, all_fields=True)[0]
                    for l, r in zip(fields, alt):
                        torch.testing.assert_close(l, r, rtol=0, atol=0)
                    actual = g + tau * obs.g[at, t, None]
                    first_kv = den.step((p, actual, v), cc, pa, mm, fix, cache)[1][0]
                    written = cache_write(den, actual, cc, pa, fix, cache["t"], projected)
                    _, layout = prefix(den, x, cc, pa, mm, fix, 4, cache, layout=True)
                    safe = R.commit_layout(den, actual, cc, pa, fix, cache, layout, depth=4)[0]
                    torch.testing.assert_close(safe, first_kv, rtol=0, atol=0)
                    for new, expected in zip(written, first_kv):
                        torch.testing.assert_close(new.index_select(-2,den.phys),
                                                   expected.index_select(-2,den.phys),rtol=0,atol=0)
                        err = (new.float()-expected.float()).abs()
                        assert err.max() < .065 and err.mean() < .001
                        print("compact writer abs error", float(err.max()),float(err.mean()),flush=True)
                for name, value in zip(ARMS, vals):
                    out[name][ix] = value.half().cpu().numpy()
    if not deep:
        reference = np.load(V.OUT / f"early_{split}.npy")[:len(rows)]
        diff = np.abs(out["d1"].astype(np.float32) - reference)
        print("block-one feature parity", float(diff.max()), float(diff.mean()), flush=True)
        assert diff.max() <= 0.0078125 and diff.mean() <= 0.0001
    for arm, a in out.items():
        assert np.isfinite(a).all()
        if not smoke:
            np.save(OUT / f"{arm}_{split}.npy", a)
    print(split, len(rows), "requests", flush=True)


def load_head(name, device=DEV):
    ck = torch.load(OUT / f"head_{name}.pt", map_location=device, weights_only=True)
    head = F.Readout(len(ck["mean"])).to(device).eval().requires_grad_(False)
    head.load_state_dict(ck["model"])
    return head, ck["mean"], ck["std"], ck["temp"]


def fit(deep=False):
    torch.set_num_threads(2)
    ck = torch.load(B.OUT / "head_120501.pt", map_location="cpu", weights_only=True)
    teacher = F.Readout(len(ck["mean"]))
    teacher.load_state_dict(ck["head"])
    teacher.eval().requires_grad_(False)
    old = {k: dict(np.load(B.OUT / f"{k}.npz")) for k in ("train", "val", "dev")}
    q = {k: F.predictions(z["features"], teacher, ck["mean"], ck["std"]) for k, z in old.items()}
    temp = ck["select"]["joint"]["temp"]
    orig = F.policy(q["dev"], "joint", temp).numpy()
    center = lambda p: p - p.mean(1, keepdim=True)
    result = {}
    for name in DEEP if deep else ARMS:
        seen = {k: torch.from_numpy(np.load(OUT / f"{name}_{k}.npy")).float() for k in old}
        x = seen["train"]
        mean = x.mean((0, 1))
        std = x.std((0, 1)).clamp_min(.02)
        x, xv = (x - mean) / std, (seen["val"] - mean) / std
        torch.manual_seed(120687)
        student = F.Readout(x.shape[-1])
        opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=.04)
        best = float("inf")
        for step in range(1, 851):
            i = torch.randint(len(x), (32,))
            opt.zero_grad(set_to_none=True)
            (center(student(x[i])) - center(q["train"][i])).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            if step in (100, 200, 400, 650, 850):
                with torch.no_grad():
                    val = float((center(student(xv)) - center(q["val"])).square().mean())
                if val < best:
                    best, at = val, step
                    selected = {k: t.detach().clone() for k, t in student.state_dict().items()}
        student.load_state_dict(selected)
        with torch.no_grad():
            new = F.policy(student((seen["dev"]-mean)/std), "joint", temp).numpy()
        acol, bcol = [np.pad(np.cumsum(p, 1), ((0, 0), (1, 0))) for p in (orig, new)]
        agreement = np.maximum(np.minimum(acol[:, 1:], bcol[:, 1:])
                               - np.maximum(acol[:, :-1], bcol[:, :-1]), 0).sum(1)
        z = old["dev"]
        result[name] = dict(validation_mse=best, selected_step=at, same_draw=float(agreement.mean()),
                            same_mode=float((orig.argmax(1) == new.argmax(1)).mean()),
                            tv=float(abs(orig-new).sum(1).mean()/2),
                            scores=F.summaries(new, z["value"], {"full_eye": orig, "chooser": z["chooser"]}, z["rows"]))
        torch.save(dict(model=selected, mean=mean, std=std, temp=temp), OUT / f"head_{name}.pt")
        np.save(OUT / f"policy_{name}.npy", new)
        print(name, {k: v for k, v in result[name].items() if k != "scores"}, flush=True)
        report = "fit_deep.json" if deep else "fit.json"
        (OUT/report).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("train", "val", "dev", "fit"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--deep",action="store_true")
    args = parser.parse_args(ARGS)
    fit(args.deep) if args.phase == "fit" else capture(args.phase,args.smoke,args.deep)
