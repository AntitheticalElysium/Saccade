"""Where does a visible creature get lost in AP1's one-step generation? (AP1 world 1, checkpoint 10, GPU.)

The canonical causal S1 replay (ap1_replay.replay, uniform look history, no engine forks), with two read-only
additions inside its sampler call:
- the predicted clean periphery x1_hat after each of the four shortcut passes from pure noise;
- one extra evaluation from the REAL target frame noised to signal tau in {0.25, 0.5, 0.75}, at that pass's code,
  with the same context, memory, place read and position (inference probes; nothing is committed).
Each is read by S1's frozen reader. A creature counts as drawn if its kind is the reader's argmax in the 3x3
neighbourhood of its t-1 place in frame t's view (as cpu_readings.py). Controls: frames with no creature in view at
t-1 or t; any creature drawn in a fixed interior neighbourhood is a false one.

If pass 1 (pure noise, context only) already lacks the creature and noised targets keep it only near tau 0.75, the
context does not carry it into the prediction. If pass 1 has it and later passes lose it, the sampler does.
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
from pathlib import Path

import numpy as np
import torch

from saccade import model as M, train as T
from saccade.eval import ap1, ap1_metrics as AM, ap1_replay as R, gates as G, s1 as S

HERE = Path(__file__).resolve().parent
CKPT = T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt"
READER = T.ROOT / "artifacts/saccade_ap1/p1_world1/s1/results.reader.pt"
DEV = torch.device("cuda")
TAUS = (0.25, 0.5, 0.75)
KIND_ID = {k: i + 1 for i, k in enumerate(G.KINDS)}
PER_KIND, MAX_T = 300, 300
STASH = {}


def opportunities(L):
    """(episode, t, kind id, t-1 place in frame t's view [2], dark) from labels only."""
    lens = L["ep_T"].astype(int)
    start = np.r_[0, np.cumsum(lens + 1)][:-1]
    rng = np.random.default_rng(161216)
    found = {k: [] for k in list(KIND_ID) + ["none"]}
    for e in range(len(lens)):
        for t in range(33, min(lens[e], MAX_T) + 1):
            s0, s1 = start[e] + t - 1, start[e] + t
            p0, p1 = L["s_pos"][s0], L["s_pos"][s1]
            seen = 0
            for kind in KIND_ID:
                rel0 = L[f"s_{kind}_p"][s0] - p0
                vis = L[f"s_{kind}_m"][s0] & (np.abs(rel0) <= [3, 4]).all(-1)
                vis1 = L[f"s_{kind}_m"][s1] & (np.abs(L[f"s_{kind}_p"][s1] - p1) <= [3, 4]).all(-1)
                seen += int(vis.sum() + vis1.sum())
                if vis.sum() == 1:
                    here = L[f"s_{kind}_p"][s0][np.flatnonzero(vis)[0]] - p1
                    if (np.abs(here) <= [2, 3]).all() and here.any():
                        found[kind].append((e, t, KIND_ID[kind], *here, L["s_light"][s1] < 0.5))
            if not seen:
                found["none"].append((e, t, 0, 1, 2, L["s_light"][s1] < 0.5))   # a fixed interior neighbourhood
    rows = []
    for k, v in found.items():
        v = np.array(v, dtype=object)
        rows.append(v[rng.choice(len(v), min(PER_KIND, len(v)), replace=False)])
    return np.concatenate(rows)


def install(model):
    den, draw, pick, sl = model.denoiser, R.draw, R.pick_cache, R.slice_chunk

    def slice_chunk(records, lo, hi, dev):
        STASH["tile"], STASH["lo"] = sl(records, lo, hi, dev), lo
        return STASH["tile"]

    def pick_cache(cache, ix):
        STASH["ix"] = ix
        return pick(cache, ix)

    def probed(evaluation, model_, cache, bank, command, bp, record, seed):
        passes, step = [], den.step

        def capture(*a, **kw):
            out = step(*a, **kw)
            if len(passes) < 2 * len(TAUS) + 2 and not isinstance(a[1], tuple):   # the physical stage only
                passes.append((out[0][0], out[0][2]))
            return out

        den.step = capture
        try:
            out = draw(evaluation, model_, cache, bank, command, bp, record, seed)
        finally:
            den.step = step
        ladder, e, _ = M.shortcut_ladder(evaluation.cfg)
        k, clamp = den.k_max, evaluation.cfg["perception"]["periphery"]["tanh_clamp"]
        t = (seed - 5000000) % 50000 // 5
        ix, tile = STASH["ix"], STASH["tile"]
        real_p, real_v = (tile[key][ix, t - STASH["lo"]].float() for key in ("p", "v"))
        gen = torch.Generator(device=DEV).manual_seed(seed + 9)
        placeholder = torch.ones((*command.shape, 2), device=DEV, dtype=torch.long)
        bank.look(placeholder)
        memory = (model_.belief.memory(bp), record)
        noised = []
        for s_, tau in ladder[1:]:
            z = lambda x: tau * x[:, None] + (1 - tau) * torch.randn((len(x), 1, *x.shape[1:]), device=DEV, generator=gen)
            g0 = torch.zeros((len(real_p), 1, M.G, den.inp[1].in_features), device=DEV)
            o, _ = den.step((z(real_p), g0, z(real_v)), torch.full((len(real_p), 1), M.shortcut_code(s_, e, k), device=DEV),
                            command, memory, placeholder, cache, pos=bank.frame[0], place=bank)
            noised.append((o[0], o[2]))
        stack = lambda xs, j: torch.stack([x[j][:, 0].float().clamp(-clamp, clamp) for x in xs], 1)
        out.update(pass_p=stack(passes[:len(ladder)], 0), pass_v=stack(passes[:len(ladder)], 1),
                   noised_p=stack(noised, 0), noised_v=stack(noised, 1), real_p=real_p, real_v=real_v)
        return out

    R.draw, R.pick_cache, R.slice_chunk = probed, pick_cache, slice_chunk
    R.fork_panel = lambda L, smoke: ({}, None, None)


def kinds(reader, p, v):
    x = torch.cat([p[..., :63, :].float(), v.float()[..., None, :].expand(*p.shape[:-2], 63, v.shape[-1])], -1)
    with torch.no_grad():
        return reader(x.reshape(-1, x.shape[-1]).to(DEV))["kind"].argmax(-1).view(*p.shape[:-2], 63).cpu().numpy()


def main():
    ck = torch.load(CKPT, weights_only=False, map_location="cpu", mmap=True)
    cfg = ck["cfg"]
    model = M.M0(cfg).to(DEV)
    split = T.D.load_split(cfg)
    T.set_reward_values(model, split["train"])
    T.set_location(model, cfg)
    model.load_state_dict(ck["model"])
    model.eval().requires_grad_(False)
    evaluation = ap1.Evaluation(ck, HERE / "unused", True, DEV)       # smoke: the digest check only (3434edcd)
    evaluation.eye = evaluation.rollout(model)
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    smoke = bool(os.environ.get("SMOKE"))
    if smoke:
        global PER_KIND
        L, PER_KIND = S.first_episodes(L, 30), 3
    rows = opportunities(L)
    print("opportunities", {k: int((rows[:, 2] == i).sum()) for k, i in dict(KIND_ID, none=0).items()}, flush=True)
    enc = S.encode(model, L, cfg, None, retain=False)                 # uniform look history
    pairs = sorted({(int(e), int(t)) for e, t in rows[:, :2]})
    index = {pt: j for j, pt in enumerate(pairs)}
    install(model)
    gen, _, _ = R.replay(evaluation, model, enc, L, np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]),
                         control_count=0)
    reader = S.load_reader(READER, CKPT, DEV)
    k = {"final": kinds(reader, gen["p"], gen["v"]), "real": kinds(reader, gen["real_p"], gen["real_v"])}
    for i in range(gen["pass_p"].shape[1]):
        k[f"pass {i + 1}"] = kinds(reader, gen["pass_p"][:, i], gen["pass_v"][:, i])
    for i, tau in enumerate(TAUS):
        k[f"real noised to {tau}"] = kinds(reader, gen["noised_p"][:, i], gen["noised_v"][:, i])
    q = np.array([index[int(e), int(t)] for e, t in rows[:, :2]])
    cells = np.array([[31 + (int(r) + a) * 9 + int(c) + b for a in (-1, 0, 1) for b in (-1, 0, 1)] for r, c in rows[:, 3:5]])
    kid, dark, ep = rows[:, 2].astype(int), rows[:, 5].astype(bool), rows[:, 0].astype(int)
    out = {"queries": len(pairs), "opportunities": len(rows)}
    for name, arr in k.items():
        got = np.take_along_axis(arr[q], cells, 1)
        hit = np.where(kid > 0, (got == kid[:, None]).any(1), (got > 0).any(1)).astype(float)
        for kind, i in dict(KIND_ID, none=0).items():
            for light, m in (("all", kid == i), ("day", (kid == i) & ~dark), ("night", (kid == i) & dark)):
                out.setdefault(f"{kind}: {light}", {})[name] = AM.measure(hit, m, ep)
    (HERE / ("creatures_smoke.json" if smoke else "creatures_gpu.json")).write_text(json.dumps(out, indent=1, default=float) + "\n")
    order = ["real", "pass 1", "pass 2", "pass 3", "pass 4", "final"] + [f"real noised to {t}" for t in TAUS]
    for key, v in out.items():
        if isinstance(v, dict):
            print(f"{key:18}", " ".join(f"{n.replace('real noised to ', 'tau')}:{v[n]['mean']:.3f}" for n in order if v.get(n)))


if __name__ == "__main__":
    main()
