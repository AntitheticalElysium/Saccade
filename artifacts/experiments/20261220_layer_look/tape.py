"""Only the deployed current-view physical pass. The corrected belief, crop and action target stay outside."""

import time, sys, shutil, json, os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from saccade import data as D, model as M, gaze_rollout as GR, chooser as C

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
OLD = ROOT.parent / "20261217_active_recollection/run"
CK = ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
Z = ROOT.parents[1] / "eda/s0"
SEEDS = (9217, 9218, 9219)


def raw(role, k):
    return np.load(OLD / f"cached_{role}/{k}.npy", mmap_mode="c")


def sites(role):
    return np.load(OLD / f"sites_{role}.npz")["rows"]


def save(tag, info):
    path = ROOT / (tag + ".json")
    tmp = path.with_suffix(".temp")
    tmp.write_text(json.dumps(info, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def guard():
    for i in range(24):
        if (
            int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) > 6500000
            and shutil.disk_usage(ROOT).free > 14 * 2**30
        ):
            return
        time.sleep(10)
    raise RuntimeError("Pressure on shared host")


def world():
    ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
    m = M.M0(ck["cfg"]).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    return m, ck


def packet(m, z, callback=None):
    den = m.denoiser
    p, v, rec, bp, pos, prev = z
    code = torch.full_like(prev, M.shortcut_code(7, 3, 8))
    a0 = GR.physical_base(den, p, v, rec, code, prev)
    coarse, light, *mods = a0
    b = m.belief.memory(bp)
    x = torch.cat([coarse, light, b + den.kind[3]], -2)
    aa = den.time_angles(torch.tensor(0.0), pos)
    d = torch.arange(81)
    r = torch.cat([(d % 9)[:, None] * den.f_space, (d // 9)[:, None] * den.f_space], -1)
    r = torch.cat((r, torch.zeros(1 + den.K, r.shape[-1])), 0)[None, None]
    entries = []
    for i, (blk, mod) in enumerate(zip(den.blocks, mods)):
        sh, sc, g, sh2, sc2, g2 = mod.chunk(6, -1)
        a = blk.attn
        q, k, vv = a.project(blk.n1(x) * (1 + sc) + sh, aa if blk.temporal else r)
        pair = torch.stack([k[:, 0], vv[:, 0]], 1)
        if callback is not None:
            callback(i, q[:, 0], pair)
        entries.append(pair)
        x = x + g * a.attend(q, k, vv)
        x = x + g2 * blk.mlp(blk.n2(x) * (1 + sc2) + sh2)
    return den.final_norm(x)[:, 0, :81], torch.stack(entries, 1)


def records(m, episodes, indices, rows, prior, generator, verify=False):
    # Closed-form S4D state immediately before the current frame. Never see the target frame in the record.
    rec = m.record
    power = rec.b.cdouble()[None] * rec.a.cdouble()[None] ** torch.arange(256)[:, None]
    power = torch.cat([power.real, power.imag], 1).float()
    xx = []
    ordered = []
    targets = []
    positions = []
    commands = []
    old_frames = []
    for e in indices:
        j = np.where(rows[:, 0] == e)[0]
        ep = episodes[e]
        t = rows[j, 1].astype(int)
        tmax = int(t.max())
        f = D.frames_of(ep, 0, tmax)
        u = torch.tensor(f)
        act = D.episode_fields(ep)["actions_taken"]
        assert np.array_equal(act[t].numpy(), rows[j, 5]) and (t > 0).all()
        positions.extend(D.position(m.cfg["memory"]["sensor"], ep, t))
        commands.extend(act[t - 1].tolist())
        targets.extend(t)
        ordered.extend(j)
        xx.append(u)
        old_frames.append(len(t))
    p0, v0 = m.perception.periphery(torch.cat(xx, 0))
    pp = []
    vv = []
    states = []
    lo = 0
    first = 0
    for count, f in zip(old_frames, xx):
        t = torch.tensor(targets[lo : lo + count])
        h = p0[first : first + len(f)]
        age = t[:, None] - torch.arange(len(f))[None]
        mat = (power[(age - 1).clamp_min(0)] * (age > 0)[:, :, None]).transpose(1, 2)
        r = (mat @ h.flatten(1)).view(len(t), 2, 32, 81, 16).permute(0, 3, 1, 4, 2).flatten(2)
        if verify and lo == 0:
            ref, _ = rec.scan(h[None], torch.zeros((1, len(h)), dtype=torch.bool), rec.zero(1))
            torch.testing.assert_close(ref[0, t], r, atol=4.0e-5, rtol=1.0e-4)
        states.append(r)
        pp.append(h[t])
        vv.append(v0[first + t])
        lo += count
        first += len(f)
    p, v = M.context_noise((torch.cat(pp)[:, None], torch.cat(vv)[:, None]), 0.875, generator)
    return (
        p,
        v,
        torch.cat(states)[:, None],
        torch.tensor(prior[ordered]).float()[:, None],
        torch.tensor(np.array(positions)).long()[:, None],
        torch.tensor(commands)[:, None],
    ), np.asarray(ordered)


def check(m, z):
    den = m.denoiser
    p, v, r, prior, pos, prev = z
    baseline, k = packet(m, z)
    a, b = k.shape[:2]
    g = torch.randn(a, 1, 9, 64)
    code = torch.full_like(prev, M.shortcut_code(7, 3, 8))
    mem = (m.belief.memory(prior), r)
    old = []
    h = den.final_norm.register_forward_hook(lambda _, args, out: old.append(out[:, 0, :81]))
    err = []
    try:
        for crop, f in [(g, 1), (-3 * g, 7)]:
            kept = []
            den.step(
                (p, crop, v), code, prev, mem, torch.full_like(pos, f), den.new_cache(), keep=kept, pos=pos
            )
            assert len(kept) == b == 8
            for j, pair in enumerate(kept):
                kv = torch.stack(list(pair), 1).reshape(a, 2, 4, -1, 64)
                if kv.shape[-2] > 86:
                    kv = kv.index_select(-2, den.phys)
                assert kv.shape == k[:, j].shape
                err.append(float((kv - k[:, j]).abs().max()))
    finally:
        h.remove()
    assert torch.equal(old[0], old[1])
    out = float((baseline - old[0]).abs().max())
    print("parity", out, max(err), k.shape, flush=True)
    assert max(out, max(err)) < 0.0002
    return dict(physical=out, kv=max(err), sharp_leak=False)


def path(role, k):
    return RUN / f"{role}_{k}.npy"


def load(role, k):
    return np.load(path(role, k), mmap_mode="c")


@torch.no_grad()
def build(role, m, episodes, smoke):
    tic = time.monotonic()
    rows = sites(role)
    n = len(rows)
    ids = np.unique(rows[:, 0])
    prior = raw(role, "pre")
    order = np.array(sorted(ids, key=lambda e: rows[rows[:, 0] == e, 1].max()))
    rng = torch.Generator().manual_seed(63891 + int(role == "train"))
    out = {}
    done = np.zeros(n, int)
    stats = {}
    for start in range(0, len(order), 8):
        guard()
        z, ix = records(m, episodes, order[start : start + 8], rows, prior, rng, not start)
        if not start:
            stats.update(check(m, tuple(v[:3] for v in z)))
            if not smoke:
                torch.save(tuple(v[:6] for v in z), RUN / f"raw_{role}.pt")
        hidden, k = packet(m, z)
        assert k.isfinite().all() and hidden.isfinite().all()
        win = GR.take_windows(hidden, C.WIN)
        if not smoke:
            for tag, v in [("kv", k.half()), ("x", win.half()), ("pos", z[-2][:, 0]), ("prev", z[-1][:, 0])]:
                if tag not in out:
                    out[tag] = np.lib.format.open_memmap(
                        path(role, tag), mode="w+", dtype=v.numpy().dtype, shape=(n, *v.shape[1:])
                    )
                out[tag][ix] = v.numpy()
        done[ix] += 1
        if start % 120 == 0:
            print(role, start, len(order), time.monotonic() - tic, len(ix), flush=True)
        if smoke and start == 8:
            return
    assert (done == 1).all()
    for v in out.values():
        v.flush()
    now = torch.from_numpy(out["x"])
    ref = torch.from_numpy(np.load(OLD / f"feats_{role}_current.npy", mmap_mode="c"))
    sims = []
    sq = []
    for j in range(0, len(ref), 64):
        x = now[j : j + 64].flatten(1).float()
        z = ref[j : j + 64].flatten(1).float()
        sims.extend(F.cosine_similarity(x, z).tolist())
        sq.extend(((x - z).square().mean(1) / z.square().mean(1)).sqrt().tolist())
    stats.update(
        count=n,
        episodes=len(order),
        seconds=time.monotonic() - tic,
        cos=float(np.mean(sims)),
        rmsfrac=float(np.mean(sq)),
    )
    save("capture_" + role, stats)
    print(stats)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    m, ck = world()
    print("checkpoint", ck["fixation_controller"]["served_version"], flush=True)
    splits = D.load_split(m.cfg)
    for role in sys.argv[1:]:
        build(
            "train" if role == "smoke" else role,
            m,
            splits["train" if role == "smoke" else role],
            role == "smoke",
        )
