"""Phase 2's paired held-out sampling on the fresh worlds, for every reader and reference in one pass: the same
case selection, parts, contexts, noise, draws, probe and ordered reductions (Phase 2's score.py, imported).
Modes: reproduce (Phase 2's reader and references on validation worlds, bit-for-bit against Phase 2's files),
validate (exact repeats), test (fresh worlds 216-311)."""

import request_heads as RH
import data_dir as D
import score as S  # Phase 2 score.py: ordered reductions patched into reader

S.RUN = D.PHASE2 / "run"  # Phase 2's trained readers and validation files stay where Phase 2 wrote them
from reader import torch, np, T, DEV, SLOT, base, data, device, memory, context, predict, Head
import sys
import time
from concurrent.futures import ThreadPoolExecutor

STATIC = ["empty", "ridge", "mean", "latest", "clear"]
NEW = list(RH.CFG["arms"])
# key: (reader, manipulation, condition). Conditions: base (live for present, cold for recall), cold, reinstated.
PRESENT = {**{k: ("static:" + k, None, "base") for k in STATIC},
           "refine": ("refine", None, "base"),
           **{k: (k, None, "base") for k in NEW},
           "prev_capable": ("prev_capable", None, "base"),
           "prev_capable_noquery": ("prev_capable", "query", "base"),
           "prev_capable_nokey": ("prev_capable", "key", "base"),
           "prev_capable_off": ("prev_capable", True, "base"),
           "prev_no_belief": ("prev_no_belief", None, "base"),
           "request_context_pre": ("request_context", "pre", "base"),
           "request_context_post": ("request_context", "post", "base"),
           "request_context_flip": ("request_context", "flip", "base"),
           "request_context_sham": ("request_context", "sham", "base"),
           "request_context_off": ("request_context", True, "base"),
           "request_context_cold": ("request_context", None, "cold"),
           "empty_cold": ("static:empty", None, "cold")}
RECALL = {"empty": ("static:empty", None, "base"),
          "exact": ("static:exact", None, "base"),
          "empty_reinstated": ("static:empty", None, "reinstated"),
          "refine": ("refine", None, "base"),
          "prev_capable": ("prev_capable", None, "base"),
          "request_context_recall": ("request_context_recall", None, "reinstated"),
          "request_context_recall_nokey": ("request_context_recall", True, "reinstated"),
          "request_context_recall_exchange": ("request_context_recall", "exchange", "reinstated"),
          "request_context_recall_force": ("request_context_recall", "force", "reinstated"),
          "no_belief_recall": ("no_belief_recall", None, "reinstated"),
          "request_context": ("request_context", None, "reinstated")}
EXTRA = ["mass_soft", "mass_stick", "null_soft", "null_stick", "logit_sensory", "logit_belief"]


def nets_for(phase2_only):
    out = {"refine": []}
    for seed in RH.CFG["training"]["seeds"]:
        out["refine"].append(S.get_nets(seed)["refine"])
        if phase2_only:
            continue
        ck = torch.load(RH.RUN / f"final{seed}.pt", map_location=DEV, weights_only=True)
        for k in NEW:
            net = RH.build(k, seed)
            net.load_state_dict(ck[k])
            out.setdefault(k, []).append(net.eval().requires_grad_(False))
        for k, net in RH.previous(seed).items():
            out.setdefault(k, []).append(net)
    return out


def pack(model, read, nets, x, rows, bind, seedn, table):
    t = np.array([j[1] for j in rows])
    c = np.array([j[2] for j in rows])
    ids = np.where(c >= 0, c, int(SLOT[0]))
    meta = S.prespec(x, t, c)
    meta["tag"] = np.array([z[0] for z in rows])
    meta["pair"] = np.array([z[3] for z in rows])
    focus = torch.tensor(ids, device=DEV)
    f = memory(x, t, replay=bind)
    aux = S.contrast(f, meta, bind)
    statics = sorted({v[0][7:] for v in table.values() if v[0].startswith("static:")} | {"empty"})
    overrides = S.controls(f, aux, bind, statics)
    cold = context(model, x, f.t, False, 0)
    base_ctx = cold if bind else context(model, x, f.t, True, 1120000 + x.world * 50 + seedn)
    again = dict(cold)
    again["bp"] = x.bp[f.t, None].float()
    draws = S.N
    width = min(2 if len(f.evt) > 405000 else draws, draws)
    if any(not v[0].startswith("static:") and v[0] != "refine" for v in table.values()):
        width = max(1, min(width, 300000 // max(len(f.evt), 1)))  # memory only
    noise = S.randoms(meta["pair"] if bind else t, x.world, draws)
    output, extra = {}, {}
    for offset in range(0, draws, width):
        n = min(width, draws - offset)
        ctxs = {"base": S.multiply(base_ctx, n), "cold": S.multiply(cold, n), "reinstated": S.multiply(again, n)}
        new = S.expand(f, n)
        sel = torch.arange(new.b, device=DEV)
        q = focus.repeat(n)
        slot = aux["cols"].repeat(n) + f.size * (sel // len(t))
        eps = tuple(y[offset * len(t) : (offset + n) * len(t)] for y in noise)
        ok = (new.evt == new.t[new.col // len(SLOT)]) if bind else (
            new.evt >= torch.tensor(meta["boundary"], device=DEV).repeat(n)[new.col // len(SLOT)])
        for key, (arm, how, cond) in table.items():
            static = arm.startswith("static:")
            choices = [None] if static else nets.get(arm, [])
            for j, h in enumerate(choices):
                name = key if static else key + str(j)
                for attr in ("deny", "force"):
                    if hasattr(new, attr):
                        delattr(new, attr)
                store = overrides[arm[7:]].repeat(n, 1, 1) if static else None
                with T.autocast(DEV, model.cfg):
                    if isinstance(h, Head):
                        h.inputs(new)
                    elif h is not None:
                        history = tuple(u.repeat(n) for u in aux[how]) if how in ("flip", "sham") else None
                        events = history[0] if history else aux["swap"].repeat(n) if how == "exchange" else None
                        off = how if how in (True, "query", "key") else False
                        qc = torch.zeros(len(new.t), 256, device=DEV) if cond == "cold" else x.bp[new.t].float()
                        h.inputs(new, qc, history=history, off=off, context_events=events)
                        if how == "pre":
                            new.deny = aux["new"].repeat(n)
                        if how == "post":
                            new.deny = aux["old"].repeat(n)
                        if how == "force":
                            new.deny = aux["focus"].repeat(n) & ~aux["erase"].repeat(n)
                            new.force = aux["erase"].repeat(n)
                    p, v = predict(model, ctxs[cond], new, h, eps, store, 4)
                assert torch.isfinite(p).all()
                res = S.probe(p, v, read)
                hard = res.argmax(-1)
                conf = res.softmax(-1)[sel, q, torch.tensor(meta["cls"], device=DEV).long().repeat(n).clip(0, 16)]
                loss = (p[sel, q] - x.p[new.t, q].float()).square().mean(-1)
                mm = (p - x.p[new.t].float()).square().mean((1, 2))
                null, mass, top = (loss.new_zeros(new.b) for _ in range(3))
                parts = [loss.new_full((new.b,), -1.0) for _ in EXTRA]
                if h is not None:
                    for w, na in new.blend:
                        null += na[slot] / 4
                        mass += S.stable_sum(new, w * ok)[slot] / 4
                        if bind:
                            peak = w.new_zeros(new.size).scatter_reduce_(0, new.col, w, "amax")
                            top += (S.stable_sum(new, w * ok * (w == peak[new.col]))[slot] > 0).float() / 4
                    if not isinstance(h, Head):
                        last = new.heads[-4:]  # the final sampler step's four reads
                        for i, heads in enumerate([list(range(h.soft)), list(range(h.soft, h.H))]):
                            if heads:
                                parts[i] = sum(S.stable_sum(new, W[:, heads].mean(1) * ok)[slot] for W, _ in last) / 4
                                parts[i + 2] = sum(Nl[slot][:, heads].mean(1) for _, Nl in last) / 4
                        if hasattr(new, "terms") and new.terms:
                            cnt = new.count.clamp(min=1).float()
                            for i in range(2):
                                parts[4 + i] = sum(S.stable_sum(new, tt[i])[slot] / cnt[slot] for tt in new.terms[-4:]) / 4
                score = [hard, loss, conf, null, mass, top, mm]
                output.setdefault(name, [[] for _ in score])
                extra.setdefault(name, [[] for _ in EXTRA])
                for i, value in enumerate(score):
                    output[name][i].append(value.view(n, len(t), *value.shape[1:]))
                for i, value in enumerate(parts):
                    extra[name][i].append(value.view(n, len(t)))
                if hasattr(new, "terms"):
                    del new.terms
    final = {k: [torch.cat(g) for g in v] for k, v in output.items()}
    keys = list(final)
    record = S.scorepack(x, read, f, meta, focus, final, keys)
    for i, e in enumerate(EXTRA):
        record[e] = torch.stack([torch.cat(extra[k][i]) for k in keys], 1).transpose(0, 2).cpu().numpy()
    return record, keys


@torch.no_grad()
def run(mode):
    m = base()
    read = S.load_reader(S.READER, S.CK, DEV)
    nets = nets_for(mode == "reproduce")
    todo = [96, 117] if mode in ("reproduce", "validate") else list(D.TEST)
    todo = [w for w in todo if mode != "test" or not (RH.RUN / f"test_{w}.npz").exists()]
    tic = time.monotonic()
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(data, todo[0]) if todo else None
        for j, w in enumerate(todo):
            x = nxt.result()
            if j + 1 < len(todo):
                nxt = pool.submit(data, todo[j + 1])
            device(x)
            x.model = m
            bundle = {}
            for bind in [False, True]:
                rows = S.candidates(x, bind)
                if not rows:
                    continue
                table = RECALL if bind else PRESENT
                if mode == "reproduce":
                    keep = {"refine", "empty", "exact"} | (set(STATIC) if not bind else set())
                    table = {k: v for k, v in table.items() if k in keep}
                allz = []
                for l0, part in enumerate(S.parts(x, rows, bind)):
                    record, arms = pack(m, read, nets, x, part, bind, l0, table)
                    if mode == "validate" and l0 == 0:
                        rep, _ = pack(m, read, nets, x, part, bind, l0, table)
                        assert np.array_equal(rep["hard"], record["hard"]) and np.array_equal(rep["mse"], record["mse"]), "repeat changed"
                        print("exact repeat", w, bind, record["hard"].shape, flush=True)
                    allz.append(record)
                g = "b" if bind else "p"
                bundle[g + "_arms"] = np.array(arms)
                for k in allz[0]:
                    bundle[g + "_" + k] = np.concatenate([a[k] for a in allz])
            bundle["seconds"] = round(time.monotonic() - tic, 3)
            print(w, len(bundle["p_t"]), len(bundle.get("b_t", [])), bundle["seconds"],
                  int(torch.cuda.max_memory_allocated() / 2**20), flush=True)
            path = RH.RUN / f"{ {'reproduce': 'reproduce', 'validate': 'val', 'test': 'test'}[mode] }_{w}.npz"
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, **bundle)
            tmp.replace(path)
            if mode == "reproduce":
                old = np.load(S.RUN / f"val_{w}.npz")
                for g in ("p", "b"):
                    names = old[g + "_arms"].tolist()
                    for i, a in enumerate(bundle[g + "_arms"].tolist()):
                        k = names.index(a)
                        for field in ("hard", "mse"):
                            same = np.array_equal(bundle[g + "_" + field][:, i], old[g + "_" + field][:, k])
                            print("reproduce", w, g, a, field, same, flush=True)
                            assert same
            del x


if __name__ == "__main__":
    RH.RUN.mkdir(exist_ok=True)
    run(sys.argv[1] if len(sys.argv) > 1 else "test")
