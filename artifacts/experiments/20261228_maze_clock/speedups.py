"""Reversible implementation comparisons for the AP1.6 learner only."""

import inspect
from dataclasses import fields

from runtime import M, TR, torch, variants

from runtime import READ, REFERENCE
import heads

DEN = M.Denoiser.forward


def paired(model, pc, t, p, rst, seq, fresh, carry, cache):
    """One larger batch for the two VJPs, common experience, and separate graph roots."""
    from refresh import Writes

    b = model.belief
    size, length = pc.fix.shape[:2]
    half, other = slice(0, size), slice(size, None)

    def twice(w):
        return torch.cat([w, w], 0)

    def dupl(c):
        return type(c)(*(twice(getattr(c, h.name)) for h in fields(c)))

    ledger = Writes(model, pc.p, pc.v, t, p) if length > 64 else None
    senses = M.Percept(*(torch.cat([x, x.detach()], 0) for x in pc.parts()), twice(pc.fix))
    em = b.percept_embed(senses, twice(rst))
    xx = b.tokens(em, *(twice(t[k][:, p:]) for k in ("reward", "terminated", "action", "felt")))
    state = tuple(dupl(z) for z in carry)
    pieces = []
    seq, fresh = twice(seq), twice(fresh)
    for a in range(0, length, 64):
        s = slice(2 * a, 2 * (a + 64))
        local = seq[:, s] - (seq[:, 2 * a - 1 : 2 * a] if a else 0)
        y, after = b(xx[:, s], state, local, fresh=fresh[:, a : a + 64])
        pieces.append(y)
        if a + 64 < length:
            h = after[-1]
            history = type(h)(*(getattr(h, v.name)[half] for v in fields(h)))
            current = ledger.append(a, y[half], history)
            state = (*after[:-1], dupl(current))
    all_states = torch.cat(pieces, 1)
    nxt = all_states[:, 1::2]
    pred = torch.cat([twice(cache).to(nxt.dtype), nxt[:, :-1]], 1) * (~twice(t["first"]))[..., None]
    return (
        pred[half],
        nxt[half],
        M.carry_rows(after, half),
        all_states[half, ::2].detach(),
        em[other],
        pred[other],
    )


def together():
    src = inspect.getsource(REFERENCE)
    a, b = src.index("        def believe(percept):"), src.index("        x0 = tuple(")
    return variants.replacement(
        REFERENCE,
        [
            (
                src[a:b],
                """        b_pred,nxt,new_carry,state,emb_d,b_pred_d=paired(model,Pc,t,P,rst,seq,fresh,carry,cache)
        new_cache=torch.cat([b_pred[:, -P:],nxt[:, -1:]],1).detach().float()
""",
            ),
            (
                "memory, hid = (model.belief.memory(b_pred), rin), []",
                "memory, hid = (model.belief.memory(b_pred), model.denoiser.record_read(rin)), []",
            ),
        ],
        paired=paired,
    )


def apply(flags, use, stack):
    if "sight" in flags:
        from saccade import asking
        import sight

        new = sight.Operator(64, 64, legacy=asking._recall)
        use(asking, "_recall", new)
        flags.remove("sight")
    if "omit" in flags:
        import omit
        from saccade import asking

        use(asking, "_sources", omit.Empty())
        flags.remove("omit")
    if "retain" in flags:
        edits = [
            (
                "y = checkpoint(self.hear, y, seen, s, use_reentrant=False) if torch.is_grad_enabled() else self.hear(y, seen, s)",
                "y = self.hear(y, seen, s)",
            )
        ]
        if "retain" in flags:
            edits.append(
                (
                    "ask = checkpoint(self.ask, z, use_reentrant=False) if torch.is_grad_enabled() else self.ask(z)",
                    "ask = self.ask(z)",
                )
            )
        use(M.PlaceMemory, "read", variants.replacement(READ, edits))
        flags.discard("retain")
        flags.discard("hear")
    if "cast" in flags:
        import cache_look

        cache_look.apply(use)
        flags.remove("cast")
    if "segments" in flags or "batch" in flags:
        import segments

        segments.apply(use, "batch" in flags, "little" in flags)
        flags.discard("little")
        flags.discard("segments")
        flags.discard("batch")
    if "memo" in flags:
        flags.remove("memo")
        baseline = M.Recollection.forward
        source = inspect.getsource(baseline)
        row = next(line for line in source.splitlines() if "p = p + (checkpoint(self.ask" in line)
        use(
            M.Recollection,
            "forward",
            variants.replacement(baseline, [(row, "            p = p + self.ask(*args)")]),
        )
    if "joined" in flags:
        from saccade import asking

        flags.remove("joined")
        use(asking.Question, "forward", variants.merged)
    if "panel" in flags:
        import panel

        flags.remove("panel")
        use(M.Block, "dense_time", panel.enable(M.Block.dense_time))
    if "frame" in flags:
        import frame

        flags.remove("frame")
        use(M.Block, "forward", frame.forward())
    if "heads" in flags:
        flags.remove("heads")
        use(M.Block, "forward", heads.forward())
    if "pair" in flags:
        flags.remove("pair")
        use(TR, "p1_losses", together())
    retain = set()
    for n in list(flags):
        if n.startswith("keep"):
            retain.update([int(k) for k in n[4:]])
            flags.remove(n)
    if "nograd" in flags or retain:
        flags.discard("nograd")
        use(
            M.Denoiser,
            "forward",
            variants.replacement(
                DEN,
                [
                    (
                        "            if self.checkpoint and self.training:",
                        "            if self.checkpoint and self.training and torch.is_grad_enabled() and i not in KEEP:",
                    )
                ],
                KEEP=tuple(sorted(retain)),
            ),
        )
    if "fastadam" in flags:
        from functools import partial

        flags.remove("fastadam")
        use(torch.optim, "AdamW", partial(torch.optim.AdamW, fused=True))
