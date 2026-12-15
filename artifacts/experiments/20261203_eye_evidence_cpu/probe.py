"""CPU same-window eye drive and pre-look evidence probe. See PLAN.md."""
import argparse
from contextlib import nullcontext
import importlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
E = importlib.import_module("artifacts.experiments.20261202_eye_finetune.eye")
REF = importlib.import_module("artifacts.experiments.20261119_increment_localization.localize")
M, D, C = E.M, E.D, E.C
HUD_WINDOW = int(np.flatnonzero((C.CENTRES.numpy() == [7, 1]).all(1))[0])
HUD = [63, 64, 65]
WIN = C.WIN.numpy()
MAP_WINDOWS = np.flatnonzero((WIN < 63).all(-1))


def amp(use_bf16):
    return torch.autocast("cpu", dtype=torch.bfloat16) if use_bf16 else nullcontext()


def concat_carry(parts):
    return tuple(type(cs[0])(*(torch.cat([vars(c)[k] for c in cs]) for k in vars(cs[0]))) for cs in zip(*parts))


def encode(model, frames, fix):
    parts = [model.perception(x, f) for x, f in zip(frames.split(64), fix.split(64))]
    return M.Percept(*(torch.cat([z.parts()[i] for z in parts]) for i in range(3)), fix)


def embed_pair(model, p, v, fix, frame, record):
    crop = M.crop(frame, fix)
    g = E.fovea(model.perception, torch.cat((crop, E.blurred_crop(crop, model.perception.acuity))))
    obs = M.Percept(p.repeat(2, 1, 1), g, v.repeat(2, 1), fix.repeat(2, 1))
    return model.belief.percept_embed(obs, record.repeat(2, 1, 1)), crop


def step(model, emb, y, t, carry, repeats):
    tok = model.belief.tokens(emb[:, None], *(y[k][:, t:t+1].repeat(repeats, 1)
                                              for k in ("reward", "terminated", "action")))
    return model.belief(tok, carry)


def trace_episodes(model, eps, labels, grids, offsets, eids, n, rng, uniform):
    size = len(eids)
    paths = rng.integers(49, size=(size, n))
    if not uniform:
        paths[rng.random((size, n)) < .8] = HUD_WINDOW
    ids = C.CENTRES[paths]
    data = E.TR.tensors(D.gather(eps, [[(e, e + 1, t, *ids[j, t].tolist()) for t in range(n)]
                                    for j, e in enumerate(eids)]), torch.device("cpu"))
    frames = data["frames"]
    base = encode(model, frames.flatten(0, 1), data["fixation"].flatten(0, 1))
    obs = M.Percept(*(x.unflatten(0, (size, n)) for x in base.parts()), data["fixation"])
    rin, rst = model.record.scan(model.record.input(obs.p), data["first"], model.record.zero(size))
    embs = model.belief.percept_embed(obs, rst)
    carry = model.belief.initial(size, "cpu")
    incoming = [torch.zeros((size, 1, 256))]
    rows_out = []

    for t in range(n - 1):
        if t >= 16 and t % 8 == 0:
            occ = np.stack([grids[e]["grid"][t:t+2].reshape(2, 63) for e in eids])
            cover = (occ[:, 0, WIN[MAP_WINDOWS]] > 0).sum(-1)
            creatures = t % 16 == 0
            chosen = np.flatnonzero(cover.max(1) > 0) if creatures else np.empty(0, dtype=int)
            rr = np.r_[np.arange(size), chosen]
            wins = np.r_[np.full(size, HUD_WINDOW), MAP_WINDOWS[cover[chosen].argmax(1)]]
            fix = C.CENTRES[wins]
            branch_size = len(rr)
            hist = M.carry_rows(carry, rr)
            aux = {k: v[rr] for k, v in data.items() if k in ("reward", "terminated", "action")}
            x, crop_t = embed_pair(model, obs.p[rr, t], obs.v[rr, t], fix, frames[rr, t], rst[rr, t])
            b, after = step(model, x, aux, t, E.doubled(hist), 2)
            x_next, crop_next = embed_pair(model, obs.p[rr, t+1], obs.v[rr, t+1], fix, frames[rr, t+1], rst[rr, t+1])
            b_next, _ = step(model, x_next.repeat(2, 1), aux, t+1,
                             concat_carry([M.carry_rows(after, z) for z in
                                           (np.arange(branch_size), np.arange(branch_size),
                                            np.arange(branch_size, 2*branch_size), np.arange(branch_size, 2*branch_size))]), 4)
            ff, fb, bf, bb = b_next[:, 0].float().chunk(4, 0)
            r_after_fine = (ff - fb).norm(dim=-1)
            r_after_blur = (bf - bb).norm(dim=-1)
            corrected_f, corrected_b = b[:, 0].float().chunk(2)
            predicted_f, predicted_b = b[:, 1].float().chunk(2)
            for j, k in enumerate(rr):
                e = eids[k]
                sl = offsets[e] + np.arange(t - 1, t + 2)
                digits = labels["s_body"][sl, :3]
                hud_values = np.concatenate([digits, labels["s_inv"][sl][:, [4, 6, 7]]], axis=-1)
                # Exact-repeat status uses the raw crop, independently of simulator labels.
                cells = WIN[wins[j]]
                map_cells = cells[cells < 63]
                pos = labels["s_pos"][sl]
                meta = dict(ep=e, t=t, window=int(wins[j]), night=bool(labels["s_light"][sl[1]] < .5),
                            still=bool(np.array_equal(pos[1], pos[2])),
                            hud_new=bool(np.any(digits[0] != digits[1])),
                            hud_changes_next=bool(np.any(digits[1] != digits[2])),
                            six_unchanged=bool(np.array_equal(hud_values[1], hud_values[2])),
                            exact_repeat=bool(torch.equal(crop_t[j], crop_next[j])),
                            creatures_stable=bool(np.array_equal(occ[k, 0, map_cells], occ[k, 1, map_cells])),
                            labels_t=digits[1], labels_next=digits[2],
                            corrected=float((corrected_f[j] - corrected_b[j]).norm()),
                            retained=float((predicted_f[j] - predicted_b[j]).norm()),
                            after_next_blur=float((fb[j] - bb[j]).norm()),
                            drive_fine=float(r_after_fine[j]), drive_blur=float(r_after_blur[j]),
                            bf=predicted_f[j].clone(), bb=predicted_b[j].clone(),
                            corrected_f=corrected_f[j].clone(), corrected_b=corrected_b[j].clone())
                rows_out.append(meta)
        values, carry = step(model, embs[:, t], data, t, carry, 1)
        incoming.append(values[:, 1:2])
    saved = (obs, rin, torch.cat(incoming, 1), data)
    return rows_out, saved


def prefix_cache(den, xp, code, prev_a, memory, fix):
    tokens, ang_s = den.embed(xp, memory, fix)
    cond = den.conds(code, prev_a)
    n, length = tokens.shape[:2]
    win, ang_t = den._window(length, torch.ones((n, length), dtype=torch.long),
                             torch.ones((n, length), dtype=torch.bool), tokens.device)
    kv = []
    for blk in den.blocks:
        if blk.temporal:
            tokens, pair = blk(tokens, cond, ang_t.expand(n, -1, -1), win, None, den.phys)
            kv.append(tuple(z[:, -den.window:] for z in pair))
        else:
            tokens, _ = blk(tokens, cond, ang_s, None, None, den.phys)
    return {"t": length, "kv": kv}


def forecasts(model, cfg, records, eids, saved, draws, rng):
    obs, rin, b_pred, c = saved
    width, tc = model.denoiser.k_max, cfg["edm"]["shortcut"]["context_signal"]
    ladder, e, d = M.shortcut_ladder(cfg)
    tc_code = M.shortcut_code(tc, width.bit_length()-1, width)
    tau = tc / width
    den = model.denoiser
    lookup = {e: k for k, e in enumerate(eids)}
    for a in range(0, len(records), 4):
        chunk = records[a:a+4]
        n = len(chunk)
        b = torch.tensor([lookup[r["ep"]] for r in chunk])
        t = torch.tensor([r["t"] for r in chunk])
        pr = t[:, None] + torch.arange(-7, 1)
        index = b[:, None]
        branches = torch.cat([torch.stack([r[name] for r in chunk])[:, None] for name in ("bf", "bb")])
        mp = model.belief.memory(b_pred[index, pr])
        mf = (model.belief.memory(branches), rin[b, t+1, None].repeat(2, 1, 1, 1))
        # RoPE is relative within this 8-frame prefix. Both test histories have the
        # same physical K/V through t because physical tokens cannot read any crop.
        xp = tuple(tau * z[index, pr] + (1-tau) * torch.randn(z[index, pr].shape, generator=rng)
                   for z in obs.parts())
        cache = prefix_cache(den, xp, torch.full((n, 8), tc_code), c["prev_action"][index, pr],
                             (mp, rin[index, pr]), obs.fix[index, pr])
        cache["kv"] = [tuple(z.repeat(2, 1, 1, 1, 1) for z in pair) for pair in cache["kv"]]
        fix = C.CENTRES[[r["window"] for r in chunk]][:, None].repeat(2, 1, 1)
        prev_action = c["action"][b, t, None].repeat(2, 1)
        targeted, window = np.zeros((n, 2)), np.zeros((n, 2))
        zero_signal = np.zeros((n, 2))
        for _ in range(draws):
            noise = tuple(torch.randn(z[b, t+1, None].shape, generator=rng)
                          for z in (obs.p, obs.v))
            p, v = (z.repeat(2, 1, *([1] * (z.ndim-2))) for z in noise)
            g = torch.zeros((2*n, 1, M.G, obs.g.shape[-1]))
            for i, (s, t_s) in enumerate(ladder):
                code = torch.full((2*n, 1), M.shortcut_code(s, e, width))
                out, _ = den.step((p, g, v), code, prev_action, mf, fix, cache)
                if i == 0:
                    err0 = (out[0][:, 0].float() - obs.p[b, t+1].float().repeat(2, 1, 1)).square().mean(-1)
                p, v = (z + (o.float().clamp(-model.perception.s, model.perception.s) - z) / (1-t_s) * d
                        for z, o in ((p, out[0]), (v, out[2])))
            err = (p[:, 0] - obs.p[b, t+1].float().repeat(2, 1, 1)).square().mean(-1)
            for j, row in enumerate(chunk):
                map_cells = WIN[row["window"]]
                ids = HUD if row["window"] == HUD_WINDOW else map_cells
                targeted[j] += err[[j, j+n]][:, ids].mean(-1).numpy()
                window[j] += err[[j, j+n]][:, :63].mean(-1).numpy()
                zero_signal[j] += err0[[j, j+n]][:, ids].mean(-1).numpy()
        for j, row in enumerate(chunk):
            row["forecast_target"] = targeted[j] / draws
            row["forecast_map"] = window[j] / draws
            row["forecast_s0"] = zero_signal[j] / draws


def select_forecasts(rows, seed, per_episode):
    rng = np.random.default_rng(seed)
    selected = []
    for e in sorted({r["ep"] for r in rows}):
        rows_ep = [r for r in rows if r["ep"] == e]
        groups = [[r for r in rows_ep if r["window"] == HUD_WINDOW and not r["hud_changes_next"] and r["still"]],
                  [r for r in rows_ep if r["window"] == HUD_WINDOW and r["hud_changes_next"]],
                  [r for r in rows_ep if r["window"] != HUD_WINDOW and r["still"] and r["creatures_stable"]]]
        for group, cap in zip(groups, per_episode):
            selected.extend(group[i] for i in sorted(rng.choice(len(group), min(cap, len(group)), replace=False)))
    return selected


def pack_rows(rows):
    cols = {}
    for k in rows[0]:
        cols[k] = (torch.stack([r[k] for r in rows]).numpy() if torch.is_tensor(rows[0][k]) else np.asarray([r[k] for r in rows]))
    for k in ("forecast_target", "forecast_map", "forecast_s0"):
        cols[k] = np.stack([r.get(k, np.full(2, np.nan)) for r in rows])
    return cols


@torch.no_grad()
def run(args):
    M.FunctionalMamba3.forward = REF.mamba3_cpu
    ck = "start" if args.model == "start" else E.OUT / "eye" / f"model_{args.model}.pt"
    model, cfg, _ = E.load(ck)
    labels, eps, grids, offsets, n = E.readout_panel(cfg, False)
    rng = np.random.default_rng(120308)
    rows = []
    total = min(args.episodes, len(eps))
    for a in range(0, total, 6):
        eids = list(range(a, min(a+6, total)))
        with amp(args.bf16):
            block, saved = trace_episodes(model, eps, labels, grids, offsets, eids, n, rng, args.uniform)
            sample = select_forecasts(block, 120312, (4, 4, 2)) if not args.no_forecast else []
            forecasts(model, cfg, sample, eids, saved, args.draws, torch.Generator().manual_seed(122302+a))
        rows.extend(block)
        print("episodes", a+len(eids), "rows", len(rows), "forecast in block", len(sample), flush=True)
    np.savez_compressed(args.out, **pack_rows(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("start", "3000"))
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--no-forecast", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args(ARGS))
