"""Codex's one-pass memory (20261221_memory_runtime, live.py `ramp`) run as he ran it, for parity.py: his trained weights,
two of his persistent worlds, twelve 64-step chunks through the training loss. Saved per chunk: the denoiser's inputs and
outputs on the pass that writes the store, its four reads, the belief's inputs and outputs, the rows written; on the last
chunk the gradients of a fixed projection of the denoiser's outputs. Mamba's age coefficient is set to zero (the canonical
read has none). Needs the package his study imports:
  git archive b9046ff5 saccade | tar -x -C $REF && ln -s $PWD/artifacts $PWD/third_party $REF
  PYTHONPATH=$REF:$PWD .venv/bin/python <this file> <out.pt>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261221_memory_runtime"))
import live as LV  # noqa: E402
from live import *  # noqa: E402,F403

CHUNKS, L, LANES = 12, 64, ((28, 2), (29, 5))


def main(out):
    LV.start()
    torch.use_deterministic_algorithms(False)
    raw = torch.load(LV.cache / "ramp/final.pt", map_location="cpu", mmap=True, weights_only=False)
    m, _ = load("joint", len(LANES), resume=raw, training=False)
    m.requires_grad_(True)
    m.denoiser.checkpoint = True
    with torch.no_grad():
        m.assoc.age.zero_()
    xs = [fixed_lane(*j, n=CHUNKS * L) for j in LANES]
    st = newstate(m, [g * 24 + j for g, j in LANES])
    den, seen, rows = m.denoiser, {}, []

    def grab(module, args, kwargs, result):
        if "den" not in seen:
            seen["den"], seen["out"] = (args, kwargs), result
    den.register_forward_hook(grab, with_kwargs=True)
    belief = m.belief.forward

    def scan(x, carry, seq_idx=None, backend=None):
        y, c = belief(x, carry, seq_idx, backend)
        seen["belief"] = (x.detach(), seq_idx, y.detach())
        return y, c
    m.belief.forward = scan
    for k in range(CHUNKS):
        seen.clear()
        last = k == CHUNKS - 1
        with torch.set_grad_enabled(last):
            terms = trainstep(m, xs, st, L, np.zeros(len(xs), bool), k, "ramp")
        args, kwargs = seen["den"]
        place = [a for a in (*args, *kwargs.values()) if isinstance(a, M.PlaceReads)]
        assert len(place) == 1
        rec = dict(args=[None if isinstance(a, M.PlaceReads) else a for a in args],
                   kwargs={n: (None if isinstance(a, M.PlaceReads) else a) for n, a in kwargs.items()},
                   out=[o.detach() for o in seen["out"]], reads={s: r.detach() for s, r in m.active.reads.reads.items()},
                   belief=seen["belief"], g1=terms["g1"].detach(),
                   chunk=fields_of(xs, st, L),
                   percept=[z for z in m.perception.tokens.parts()])
        if last:
            g = torch.Generator(device=dev).manual_seed(11)
            loss = sum((o.float() * torch.randn(o.shape, device=dev, generator=g)).sum() for o in seen["out"])
            named = {n: p for n, p in m.named_parameters() if n.startswith(("denoiser.", "visual."))}
            grads = torch.autograd.grad(loss, list(named.values()), allow_unused=True)
            rec["grads"] = {n: g for n, g in zip(named, grads) if g is not None}
        rows.append(cpu(rec))
        print(k, float(terms["g1"]), flush=True)
    db = st.db.rows
    torch.save(dict(chunks=rows, slots=S, sim=similarity().cpu(), off=layout.OFF,
                    db=cpu({k: db[k] for k in ("sensory", "visual_key", "quality", "key", "value")}),
                    weights=cpu(dict(m.state_dict())), cfg=m.cfg), out)


def fields_of(xs, st, L):
    c, _ = batch(xs, st.db.t - L, L)
    return {k: c[k] for k in ("valid", "episode", "position", "first", "prev_action", "fixation")}


def cpu(v):
    if torch.is_tensor(v):
        return v.detach().cpu()
    if isinstance(v, dict):
        return {k: cpu(x) for k, x in v.items()}
    return type(v)(cpu(x) for x in v) if isinstance(v, (list, tuple)) else v


if __name__ == "__main__":
    main(sys.argv[1])
