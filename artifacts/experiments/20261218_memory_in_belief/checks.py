"""Preflight on validation worlds 96-97 (never trained on): exactness at the start (zero output projection), the chunked world read against
Phase 2's single-frame code, causality of Mamba's read, and where gradients go."""

import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as TR  # noqa: E402
from train import MM, R, M, T, torch, DEV, P, S  # noqa: E402

torch.use_deterministic_algorithms(True, warn_only=True)               # ordered sums (CUBLAS_WORKSPACE_CONFIG=:4096:8)


def setup():
    m, opt, head, wopt, cfg = TR.load()
    streams = [TR.Stream(w, R.data(w), m) for w in (96, 97)]
    for st in streams:
        st.t = 384
    c, Pf, ts = TR.chunk(streams)
    return m, head, cfg, streams, c, Pf, ts


def run(m, head, cfg, streams, c, Pf, ts, with_store=True, grad=False):
    B = len(streams)
    m.perception.stored = Pf
    qt, qv = torch.as_tensor(ts[:, P:], device=DEV), torch.as_tensor(c["valid"][:, P:], device=DEV)
    m.belief.store = MM.store_context(m.belief, [s.exp for s in streams], qt, qv) if with_store else None
    m.denoiser.place.current = MM.WorldReads(head, m.denoiser, [(s.xw, ts[b]) for b, s in enumerate(streams)], Pf.fix, state={})
    torch.manual_seed(5)
    with torch.set_grad_enabled(grad):
        out = T.p1_losses(m, c, m.belief.initial(B, DEV), torch.zeros(B, P + 1, 256, device=DEV), None, cfg,
                          np.zeros(B, bool), 15625, None, m.record.zero(B, DEV), None, {})
    seen = m.belief.seen.clone()
    return out[0], seen


def main():
    m, head, cfg, streams, c, Pf, ts = setup()
    rep = {}
    # 1. At the start (zero projection): identical losses and beliefs with and without the store.
    a, ba = run(m, head, cfg, streams, c, Pf, ts, True)
    b, bb = run(m, head, cfg, streams, c, Pf, ts, False)
    rep["start_terms_equal"] = all(torch.equal(a[k], b[k]) for k in a)
    rep["start_beliefs_equal"] = bool(torch.equal(ba, bb))
    rep["terms"] = {k: float(v) for k, v in a.items()}
    assert rep["start_terms_equal"] and rep["start_beliefs_equal"]
    # 2. Chunked world read = Phase 2's single-frame code, frame by frame (same hidden states).
    gen = torch.Generator(device=DEV).manual_seed(3)
    x = torch.randn(2, P + S, M.NT + 1, cfg["denoiser"]["width"], device=DEV, generator=gen)
    wr = MM.WorldReads(head, m.denoiser, [(s.xw, ts[b]) for b, s in enumerate(streams)], Pf.fix, state={})
    worst = scale = 0.0
    with torch.no_grad():
        for depth in range(4):
            chunked = wr.compute(depth, x[:, :, : M.NT])
            for b, st in enumerate(streams):
                for u in (P, P + 17, P + S - 1):
                    f = R.memory(st.xw, np.array([ts[b, u]]))
                    head.inputs(f)
                    one = head.retrieve(f, x[b, u][None, None, : M.NT], depth)
                    buf = torch.zeros(1, 82, 16, device=DEV)
                    buf[:, st.xw.slots] = one.view(1, -1, 16)
                    ref = m.denoiser.place.tokens(buf.flatten(1)[:, None], Pf.fix[b, u][None, None])
                    worst = max(worst, float((ref[0, 0] - chunked[b, u]).abs().max()))
                    scale = max(scale, float(ref.abs().max()))
    rep["world_read_max_abs_diff"], rep["world_read_max_abs"] = worst, scale
    assert worst <= 1e-6 * scale, (worst, scale)                         # fp32 rounding: summation order differs by shape
    # 3. Causality with the read open (projection set to small random weights): too-new entries cannot move a query.
    gen = torch.Generator(device=DEV).manual_seed(11)
    with torch.no_grad():
        m.belief.read.out.weight.copy_(torch.randn(m.belief.read.out.weight.shape, device=DEV, generator=gen) * 0.02)
    a, ba = run(m, head, cfg, streams, c, Pf, ts, True)
    rep["open_belief_change"] = float((ba - bb).abs().max())
    assert rep["open_belief_change"] > 0
    focus = 20
    tq = int(ts[0, P + focus])
    exp = streams[0].exp
    keep = exp.val.clone()
    too_new = (exp.stamp > tq - 5) & (exp.life == exp.lives[tq])
    exp.val[too_new] = torch.randn_like(exp.val[too_new].float()).to(exp.val.dtype) * 3
    a2, ba2 = run(m, head, cfg, streams, c, Pf, ts, True)
    exp.val.copy_(keep)
    split = P + focus + 1                                                # b_pred[t] is the belief predicted for frame t
    rep["too_new_effect_up_to_focus"] = float((ba2[0, :split] - ba[0, :split]).abs().max())
    rep["too_new_effect_later"] = float((ba2[0, split + 5:] - ba[0, split + 5:]).abs().max())
    assert rep["too_new_effect_up_to_focus"] == 0 and rep["too_new_effect_later"] > 0
    # 4. Gradients: from zero only the projection learns (upstream x answer); once non-zero, the whole read and the
    # lower mixers learn from it. Frozen parts never get one.
    for label, init in (("zero", 0.0), ("open", 0.02)):
        with torch.no_grad():
            w = m.belief.read.out.weight
            w.copy_(torch.randn(w.shape, device=DEV, generator=gen) * init)
            m.belief.read.out.bias.zero_()
        m.zero_grad(set_to_none=True)
        terms, _ = run(m, head, cfg, streams, c, Pf, ts, True, grad=True)
        (m.harmoniser(T.groups(terms)) + terms["noise"]).backward()
        g = {n: (0.0 if p.grad is None else float(p.grad.norm())) for n, p in m.belief.read.named_parameters()}
        rep[f"read_grads_{label}"] = g
        rep[f"mixer0_grad_{label}"] = float(sum(p.grad.norm() for p in m.belief.mixers[0].parameters() if p.grad is not None))
        rep[f"frozen_with_grad_{label}"] = [n for n, p in m.named_parameters() if p.grad is not None and not n.startswith("belief.")]
    assert rep["read_grads_zero"]["out.weight"] > 0 and rep["read_grads_zero"]["q.weight"] == 0
    assert all(v > 0 for v in rep["read_grads_open"].values())
    assert not rep["frozen_with_grad_open"]
    rep["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(json.dumps(rep, indent=1))
    (HERE / "preflight.json").write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
