"""Evaluation on the fresh worlds 216-311 (PLAN.md). Beliefs are recomputed per world for each switch; the world's
predictions use Phase 2's single-frame harness (live context, 4 sampler steps, 4 paired draws, its probe and scoring)."""

import copy
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as TR  # noqa: E402
from train import MM, R, RH, M, T, torch, DEV, CFG  # noqa: E402
import score as S  # noqa: E402  Phase 2 score.py

S.RUN = RH.D.PHASE2 / "run"
AUDIT = HERE.parent / "20261218_request_audit"
LAWS = json.loads((AUDIT / "laws.json").read_text())
EVENTS = np.load(AUDIT / "events.npz")
OUT = HERE / "run"
STATIC = ["empty", "ridge", "latest"]
ARMS = {"empty_ap1": ("static:empty", "ap1"), "blend_ap1": ("static:ridge", "ap1"), "latest_ap1": ("static:latest", "ap1"),
        "phase2_ap1": ("phase2", "ap1"), "world_ap1": ("world", "ap1"), "world_on": ("world", "on"),
        "world_off": ("world", "off"), "world_shuffled": ("world", "shuffled"), "empty_on": ("static:empty", "on"),
        "empty_off": ("static:empty", "off")}
CROSS = ["on", "off", "shuffled", "force", "deny8", "ap1"]


def models(path):
    m, _, head, _, cfg = TR.load()
    ck = torch.load(path, map_location=DEV, weights_only=False) if path else None
    original = {k: v.clone() for k, v in m.belief.state_dict().items() if not k.startswith("read.")}
    if ck:
        m.belief.load_state_dict(ck["belief"])
        m.harmoniser.load_state_dict(ck["harmoniser"])
        head.load_state_dict(ck["world_reader"])
    tuned = {k: v.clone() for k, v in m.belief.state_dict().items()}
    old = RH.build("no_belief", 1812)
    old.load_state_dict(torch.load(RH.RUN / "final1812.pt", map_location=DEV, weights_only=True)["no_belief"])
    m.eval().requires_grad_(False)
    for net in (head, old):
        net.eval().requires_grad_(False)
    return m, head, old, original, tuned, ck["k"] + 1 if ck else 0


@torch.no_grad()
def beliefs(m, xw, exp, copies=1, read=True, edit=None):
    """Predicted belief for every frame (b_pred, as the denoiser receives it), Mamba run over the whole world in
    256-frame chunks with carry. edit(store, t) changes the copies' read masks (per-case switches)."""
    n, z = xw.n, xw.z
    to = lambda a: torch.as_tensor(np.asarray(a[:n]), device=DEV)
    first, act, rew, done = to(z["first"]), to(z["act"]).long(), to(z["reward"]).float(), to(z["done"])
    carry, record = m.belief.initial(copies, DEV), m.record.zero(copies, DEV)
    out = torch.zeros(copies, n, 256, device=DEV)
    pred = torch.zeros(copies, 256, device=DEV)
    for a in range(0, n, 256):
        t = torch.arange(a, min(a + 256, n), device=DEV)
        rep = lambda u: u[t][None].expand(copies, *u[t].shape)
        Pc = M.Percept(rep(xw.p).float(), rep(xw.g).float(), rep(xw.v).float(), rep(xw.fix))
        f = rep(first)
        with T.autocast(DEV, m.cfg):
            _, rs = m.record.scan(m.record.input(Pc.p, Pc.g, Pc.fix), f, record)
            record = rs[:, -1]
            emb = m.belief.percept_embed(Pc, rs)
            x = m.belief.tokens(emb, rep(rew), rep(done), rep(act))
            m.belief.store = None
            if read:
                s = MM.store_context(m.belief, [exp], t[None], torch.ones(1, len(t), dtype=torch.bool, device=DEV))
                s.key_in, s.val_in, s.earlier = (u.expand(copies, *u.shape[1:]) for u in (s.key_in, s.val_in, s.earlier))
                s.mask = s.mask.repeat(copies, 1, 1)
                if edit is not None:
                    edit(s, t)
                m.belief.store = s
            y, carry = m.belief(x, carry, f.long().cumsum(1).repeat_interleave(2, 1))
        nxt = y[:, 1::2].float()
        out[:, t] = torch.cat([pred[:, None], nxt[:, :-1]], 1) * (~f)[..., None]
        pred = nxt[:, -1]
    m.belief.store = None
    return out


def frames(m, read, x, rows, arms, bps, heads, weights, keep_p=False):
    """Phase 2's paired sampling (score.pack's procedure) for rows of one world, every arm a (reader, belief) pair.
    weights[cond]: the belief module that produced those beliefs; its belief-to-world projection is used with them."""
    now = [None]

    def use(cond):
        if now[0] != cond:
            m.belief.load_state_dict(weights[cond], strict=False)
            now[0] = cond

    t = np.array([j[1] for j in rows])
    c = np.array([j[2] for j in rows])
    ids = np.where(c >= 0, c, int(R.SLOT[0]))
    meta = S.prespec(x, t, c)
    meta["tag"] = np.array([z[0] for z in rows])
    meta["pair"] = np.array([z[3] for z in rows])
    focus = torch.tensor(ids, device=DEV)
    f = R.memory(x, t)
    aux = S.contrast(f, meta, False)
    overrides = S.controls(f, aux, False, STATIC)
    ctxs = {}
    for cond in sorted({cond for _, cond in arms.values()}):
        use(cond)
        x.bp = bps[cond]
        ctxs[cond] = R.context(m, x, f.t, True, 1120000 + x.world * 50)
    draws = S.N
    width = max(1, min(draws, 300000 // max(len(f.evt), 1)))
    noise = S.randoms(t, x.world, draws)
    output, kept = {}, {}
    for offset in range(0, draws, width):
        n = min(width, draws - offset)
        new = S.expand(f, n)
        sel = torch.arange(new.b, device=DEV)
        q = focus.repeat(n)
        eps = tuple(y[offset * len(t): (offset + n) * len(t)] for y in noise)
        for name, (arm, cond) in arms.items():
            static = arm.startswith("static:")
            h = None if static else heads[arm]
            store = overrides[arm[7:]].repeat(n, 1, 1) if static else None
            use(cond)
            with T.autocast(DEV, m.cfg):
                if h is not None:
                    h.inputs(new)
                p, v = R.predict(m, S.multiply(ctxs[cond], n), new, h, eps, store, 4)
            res = S.probe(p, v, read)
            hard = res.argmax(-1)
            conf = res.softmax(-1)[sel, q, torch.tensor(meta["cls"], device=DEV).long().repeat(n).clip(0, 16)]
            loss = (p[sel, q] - x.p[new.t, q].float()).square().mean(-1)
            mm = (p - x.p[new.t].float()).square().mean((1, 2))
            zero = loss.new_zeros(new.b)
            score = [hard, loss, conf, zero, zero, zero, mm]
            output.setdefault(name, [[] for _ in score])
            for i, value in enumerate(score):
                output[name][i].append(value.view(n, len(t), *value.shape[1:]))
            if keep_p:
                kept.setdefault(name, []).append(p.view(n, len(t), 81, 16)[:, :, 64:66].float().cpu())
    final = {k: [torch.cat(g) for g in v] for k, v in output.items()}
    record = S.scorepack(x, read, f, meta, focus, final, list(final))
    if keep_p:
        record["counter"] = torch.stack([torch.cat(kept[k]) for k in final], 1).numpy()   # [draws, arms, rows, 2, 16]
    return record, list(final)


def cases(world):
    g, lane = divmod(world, 24)
    lab = np.load(AUDIT / "run" / f"logged{g}.npz")
    out = []
    for ev in LAWS["batches"].get(str(g), {}).get("strict", []):
        if ev["world"] != world:
            continue
        field, delta, slot = ("raw", "d", 65) if ev["tag"] == "drink" else ("food", "f", 64)
        t0 = int(lab["time"][lane, ev["action_index"]])
        src = int(lab["time"][lane, ev["source"]])
        after = int(lab[field][lane, ev["action_index"]]) + int(lab[delta][lane, ev["action_index"]])
        out.append(dict(t=t0, source=src, slot=slot, tag=ev["tag"], before=int(lab[field][lane, ev["action_index"]]),
                        after=after, law=ev["law"]))
    return out


def decoders():
    """Codex's nearest-example readout (20261218_request_audit/hud.py): every fifth pre-action reading, fit worlds."""
    out = {}
    for slot, field in ((65, "raw"), (64, "food")):
        xs, ys = [], []
        for g in range(4):
            lab = np.load(AUDIT / "run" / f"logged{g}.npz")
            p = np.load(RH.D.DATA / f"{g}_p.npy", mmap_mode="r")
            tt = lab["time"][:, ::5]
            xs.append(p[np.arange(24)[:, None], tt, slot].reshape(-1, 16))
            ys.append(lab[field][:, ::5].ravel())
        out[slot] = (cKDTree(np.concatenate(xs).astype(float)), np.concatenate(ys))
    return out


@torch.no_grad()
def world(m, head, old, original, tuned, read, w):
    x = R.data(w)
    R.device(x)
    x.model = m
    exp = MM.Experience(x, x.z)
    m.belief.load_state_dict(original, strict=False)
    bps = {"ap1": beliefs(m, x, exp, read=False)[0]}
    m.belief.load_state_dict(tuned)
    bps["on"] = beliefs(m, x, exp)[0]
    bps["off"] = beliefs(m, x, exp, read=False)[0]
    sh = copy.copy(exp)                                                   # Codex: memory shuffled. Each entry keeps its
    perm = torch.randperm(exp.val.shape[0], generator=torch.Generator(device=DEV).manual_seed(w), device=DEV)
    sh.val = exp.val[perm]                                                # address, time and mask; its content moves
    bps["shuffled"] = beliefs(m, x, sh)[0]
    heads = {"world": head, "phase2": old}
    bundle = {}
    rows = S.candidates(x, False)
    ev = np.flatnonzero(EVENTS["world"] == w)
    rows += [("sleep_" + str(EVENTS["tag"][i]), int(EVENTS["t"][i]), -1, -1, -1) for i in ev]
    weights = {"ap1": original, "on": tuned, "off": tuned, "shuffled": tuned, "force": tuned, "deny8": tuned}
    recs = [frames(m, read, x, part, ARMS, bps, heads, weights)[0] for part in S.parts(x, rows, False)]
    for k in recs[0]:
        bundle["p_" + k] = np.concatenate([r[k] for r in recs])
    bundle["p_arms"] = np.array(list(ARMS))
    life_start = x.d["first"]
    allc = cases(w)
    cs = [c for c in allc if c["t"] + 1 - 8 >= life_start[c["t"] + 1]]        # the live context needs 8 frames of this life
    bundle["c_skipped_early"] = len(allc) - len(cs)
    if cs:
        n = len(cs)
        t0 = torch.tensor([c["t"] for c in cs], device=DEV)
        src = torch.tensor([c["source"] for c in cs], device=DEV)

        def force(s, t, j):
            q = (t[None] == t0[j][:, None])                                  # [cases, chunk]: the interaction's query
            if q.any():
                e = torch.arange(s.mask.shape[-1], device=DEV)
                only = (e[None, None] == src[j][:, None, None]) & q[..., None]
                s.mask = torch.where(q[..., None], s.mask & only, s.mask)
                s.force = only

        def deny(s, t, j):
            s.mask = s.mask & ~(t[None] > (t0[j][:, None] - 8))[..., None]

        bps_case = {"on": bps["on"], "off": bps["off"], "shuffled": bps["shuffled"], "ap1": bps["ap1"]}
        m.belief.load_state_dict(tuned)
        groups = np.array_split(np.arange(n), (n + 3) // 4)
        fb = torch.cat([beliefs(m, x, exp, len(j), edit=lambda s, t, j=j: force(s, t, j)) for j in groups])
        db = torch.cat([beliefs(m, x, exp, len(j), edit=lambda s, t, j=j: deny(s, t, j)) for j in groups])
        crow = [("cross", c["t"] + 1, -1, -1, -1) for c in cs]
        out = []
        for j in range(n):
            per = dict(bps_case, force=fb[j], deny8=db[j])
            arms = {f"world_{k}": ("world", k) for k in CROSS}
            arms["blend_ap1"] = ("static:ridge", "ap1")
            rec, names = frames(m, read, x, [crow[j]], arms, per, heads, weights, keep_p=True)
            out.append(rec["counter"][:, :, 0])
        bundle["c_counter"] = np.stack(out, 1)                            # [draws, cases, arms, 2, 16]
        bundle["c_arms"] = np.array(names)
        for key in ("t", "source", "slot", "before", "after", "law"):
            bundle["c_" + key] = np.array([c[key] for c in cs])
        bundle["c_tag"] = np.array([c["tag"] for c in cs])
        bundle["c_truth"] = np.stack([x.p[c["t"] + 1, 64:66].float().cpu().numpy() for c in cs])
    bundle["belief_change_rms"] = float((bps["on"] - bps["off"]).square().mean().sqrt())
    bundle["belief_change_vs_ap1_rms"] = float((bps["on"] - bps["ap1"]).square().mean().sqrt())
    return bundle


def main():
    path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "none" else None
    tag = sys.argv[2] if len(sys.argv) > 2 else "test"
    todo = [int(a) for a in sys.argv[3:]] or list(range(CFG["evaluation"]["worlds"][0], CFG["evaluation"]["worlds"][1] + 1))
    import os
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("EVAL_GPU_FRACTION", "0.9")))
    m, head, old, original, tuned, k = models(path)
    read = S.load_reader(S.READER, S.CK, DEV)
    for w in todo:
        dst = OUT / f"{tag}_{w}.npz"
        if dst.exists():
            continue
        b = world(m, head, old, original, tuned, read, w)
        np.savez_compressed(dst, **b)
        print(w, len(b["p_t"]), len(b.get("c_t", [])), round(b["belief_change_rms"], 5), flush=True)


if __name__ == "__main__":
    main()
