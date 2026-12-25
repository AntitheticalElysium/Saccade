"""Phase 2's paired held-out sampling for the capability readers: same cases, parts, contexts, noise, draws,
probe and ordered reductions (score.py is imported, including its deterministic sums). Phase 2's own readers
can be run alongside to confirm exact reproduction, so every archived Phase 2 arm pairs with these arms."""

import heads as Hd
import score as S  # Phase 2 score.py: patches reader.add / reader.softmax with ordered reductions
from reader import torch, np, T, DEV, SLOT, base, data, device, memory, context, predict
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# arm name -> (trained reader, manipulation). Manipulations follow Phase 2's locked diagnostics.
PRESENT = {
    "capable": ("capable", None),
    "softmax_only": ("softmax_only", None),
    "no_belief": ("no_belief", None),
    "capable_pre": ("capable", "pre"),
    "capable_post": ("capable", "post"),
    "capable_flip": ("capable", "flip"),
    "capable_sham": ("capable", "sham"),
    "capable_off": ("capable", "off"),
    "capable_cold": ("capable", "cold"),
}
RECALL = {
    "capable": ("capable", None),
    "softmax_only": ("softmax_only", None),
    "no_belief": ("no_belief", None),
    "capable_exchange": ("capable", "exchange"),
    "capable_erase": ("capable", "erase"),
    "capable_drift": ("capable", "drift"),
    "capable_force": ("capable", "force"),
}
EXTRA = ["mass_soft", "mass_stick", "null_soft", "null_stick"]


def nets_for(seeds, phase2):
    out = {k: [] for k in Hd.CFG["arms"]}
    if phase2:
        out["refine"] = []
    for seed in seeds:
        if phase2:
            out["refine"].append(S.get_nets(seed)["refine"])
            continue
        ck = torch.load(Hd.RUN / f"final{seed}.pt", map_location=DEV, weights_only=True)
        for k in Hd.CFG["arms"]:
            net = Hd.build(k, seed)
            net.load_state_dict(ck[k])
            out[k].append(net.eval().requires_grad_(False))
    return {k: v for k, v in out.items() if v}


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
    cold = context(model, x, f.t, False, 0)
    ctx = cold if bind else context(model, x, f.t, True, 1120000 + x.world * 50 + seedn)
    draws = S.N
    width = min(2 if len(f.evt) > 405000 else draws, draws)
    if "refine" not in table:
        # Memory only: the new readers hold ~4x more per entry. Each draw keeps its own noise and context.
        width = max(1, min(width, 300000 // max(len(f.evt), 1)))
    noise = S.randoms(meta["pair"] if bind else t, x.world, draws)
    output, extra = {}, {}
    for offset in range(0, draws, width):
        n = min(width, draws - offset)
        regular, empty = S.multiply(ctx, n), S.multiply(cold, n)
        new = S.expand(f, n)
        sel = torch.arange(new.b, device=DEV)
        q = focus.repeat(n)
        slot = aux["cols"].repeat(n) + f.size * (sel // len(t))
        eps = tuple(y[offset * len(t) : (offset + n) * len(t)] for y in noise)
        ok = (new.evt == new.t[new.col // len(SLOT)]) if bind else (
            new.evt >= torch.tensor(meta["boundary"], device=DEV).repeat(n)[new.col // len(SLOT)])
        for key, (arm, how) in table.items():
            if arm not in nets:
                continue
            for j, h in enumerate(nets[arm]):
                name = key + str(j)
                for attr in ("deny", "force"):
                    if hasattr(new, attr):
                        delattr(new, attr)
                with T.autocast(DEV, model.cfg):
                    if arm == "refine":
                        h.inputs(new)
                    else:
                        history = tuple(u.repeat(n) for u in aux[how]) if how in ("flip", "sham") else None
                        events = history[0] if history else aux["swap"].repeat(n) if how == "exchange" else None
                        cond = how if how in ("cold", "drift") else "present"
                        h.inputs(new, Hd.query_context(x, new.t, cond), history=history, off=how == "off",
                                 context_events=events)
                    if how == "pre":
                        new.deny = aux["new"].repeat(n)
                    if how == "post":
                        new.deny = aux["old"].repeat(n)
                    if how == "erase":
                        new.deny = aux["erase"].repeat(n)
                    if how == "force":
                        new.deny = aux["focus"].repeat(n) & ~aux["erase"].repeat(n)
                        new.force = aux["erase"].repeat(n)
                    p, v = predict(model, empty if how == "cold" else regular, new, h, eps, None, 4)
                assert torch.isfinite(p).all()
                res = S.probe(p, v, read)
                hard = res.argmax(-1)
                conf = res.softmax(-1)[sel, q, torch.tensor(meta["cls"], device=DEV).long().repeat(n).clip(0, 16)]
                loss = (p[sel, q] - x.p[new.t, q].float()).square().mean(-1)
                mm = (p - x.p[new.t].float()).square().mean((1, 2))
                null, mass, top = (loss.new_zeros(new.b) for _ in range(3))
                for w, na in new.blend:
                    null += na[slot] / 4
                    mass += S.stable_sum(new, w * ok)[slot] / 4
                    if bind:
                        peak = w.new_zeros(new.size).scatter_reduce_(0, new.col, w, "amax")
                        top += (S.stable_sum(new, w * ok * (w == peak[new.col]))[slot] > 0).float() / 4
                parts = [loss.new_full((new.b,), -1.0) for _ in EXTRA]
                if arm != "refine":
                    soft = list(range(h.soft))
                    stick = list(range(h.soft, h.H))
                    for i, heads in enumerate([soft, stick]):
                        if not heads:
                            continue
                        parts[i] = sum(S.stable_sum(new, W[:, heads].mean(1) * ok)[slot] for W, _ in new.heads) / 4
                        parts[i + 2] = sum(Nl[slot][:, heads].mean(1) for _, Nl in new.heads) / 4
                score = [hard, loss, conf, null, mass, top, mm]
                output.setdefault(name, [[] for _ in score])
                extra.setdefault(name, [[] for _ in EXTRA])
                for i, value in enumerate(score):
                    output[name][i].append(value.view(n, len(t), *value.shape[1:]))
                for i, value in enumerate(parts):
                    extra[name][i].append(value.view(n, len(t)))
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
    phase2 = mode == "reproduce"
    nets = nets_for(Hd.CFG["training"]["seeds"], phase2)
    todo = [96, 117] if mode in ("reproduce", "validate") else list(range(120, 216))
    prefix = {"reproduce": "reproduce", "validate": "val", "test": "test"}[mode]
    todo = [w for w in todo if mode != "test" or not (Hd.RUN / f"test_{w}.npz").exists()]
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
                if phase2:
                    table = {"refine": ("refine", None)}
                allz = []
                for l0, part in enumerate(S.parts(x, rows, bind)):
                    record, arms = pack(m, read, nets, x, part, bind, l0, table)
                    if mode == "validate" and l0 == 0:
                        rep, _ = pack(m, read, nets, x, part, bind, l0, table)
                        assert np.array_equal(rep["hard"], record["hard"]) and np.array_equal(rep["mse"], record["mse"]), "repeat changed"
                        print("exact repeat", w, bind, record["hard"].shape, flush=True)
                    allz.append(record)
                group = "b" if bind else "p"
                bundle[group + "_arms"] = np.array(arms)
                for k in allz[0]:
                    bundle[group + "_" + k] = np.concatenate([a[k] for a in allz])
            bundle["seconds"] = round(time.monotonic() - tic, 3)
            print(w, len(bundle["p_t"]), len(bundle.get("b_t", [])), bundle["seconds"],
                  int(torch.cuda.max_memory_allocated() / 2**20), flush=True)
            path = Hd.RUN / f"{prefix}_{w}.npz"
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, **bundle)
            tmp.replace(path)
            if phase2:
                old = np.load(S.RUN / f"val_{w}.npz")
                for g in ("p", "b"):
                    names = old[g + "_arms"].tolist()
                    for i, a in enumerate(bundle[g + "_arms"].tolist()):
                        k = names.index(a)
                        for field in ("hard", "mse", "mass", "null"):
                            same = np.array_equal(bundle[g + "_" + field][:, i], old[g + "_" + field][:, k])
                            print("reproduce", w, g, a, field, same, flush=True)
                            assert same
            del x


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "test")
