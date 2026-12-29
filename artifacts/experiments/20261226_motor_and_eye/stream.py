"""One or two causal passes of the pilot motor with identical layer parameters.

The pass selector is outside the neural model. The same projection reads
all before/after evidence. Time keys are matched to their own physical step.
"""

from context import MO, M, torch, F
from dataclasses import dataclass

CONFIG = {
    "parallel": ("two", "residual"),
    "packed": ("pilot", "residual"),
    "carry": ("carry", "residual"),
    "carry_direct": ("carry", "direct"),
    "split": ("split", "direct"),
    "split_skip": ("split", "residual"),
    "late": ("late", "direct"),
    "early": ("early", "direct"),
}


@dataclass
class Decision:
    logits: torch.Tensor
    early: torch.Tensor
    memory: dict
    plan: torch.Tensor
    final: torch.Tensor


class Motor(MO.Motor):
    """Same trained parameter names and shapes as the pilot."""

    def __init__(self, cfg, codes, kind):
        super().__init__(cfg, codes)
        self.kind = kind

    def seed(self, f, seen):
        b, s = seen.row.shape
        given, kin = self.present(f, seen)
        beliefs = torch.stack([f.standard("belief", v) for v in (seen.before, seen.after)], 2)
        h = self.start + (self.moment(kin.unflatten(0, (b, s))) + self.belief(beliefs)).unflatten(-1, self.start.shape)
        there = torch.cat([f.there(), f.on.new_ones(5)])
        return h, given, there

    def stage(self, x, lo, hi, post, seen, there, given, mem, past, next_, collect=None):
        B, S, T, _ = x.shape
        w = self.window
        cond = F.silu(seen.cond.float())
        for i in range(lo, hi):
            block = self.layers[i]
            wk, wv, ok = seen.layers[i]
            shift, scale, gate, shift2, scale2, gate2 = block.mod(cond).unsqueeze(2).chunk(6, -1)
            proj = block.attn.qkv(block.n1(x) * (1 + scale) + shift).unflatten(-1, (3, block.attn.H, block.attn.hd))
            q, k, v = (z.transpose(-3, -2) for z in proj.unbind(-3))
            q, k = block.attn.qn(q), block.attn.kn(k)
            if block.temporal:
                key = (i, post)
                old = past.get(key)
                if old is None:
                    old = tuple(z.new_zeros(B, w, *z.shape[2:]) for z in (k, v))
                k, v = (torch.cat([o.to(z.dtype), z], 1) for z, o in zip((k, v), old))
                next_[key] = tuple(z[:, -w:].detach() for z in (k, v))
                back = torch.arange(S, device=x.device)[:, None] + torch.arange(w + 1, device=x.device)
                phases = torch.cat([seen.turns, seen.turn[:, :, None]], 2)
                k = M.rope(k[:, back], phases[:, :, :, None]).transpose(2, 3).flatten(3, 4)
                v = v[:, back].transpose(2, 3).flatten(3, 4)
                q = M.rope(q, seen.turn[:, :, None])
                own = seen.window.repeat_interleave(T, -1)
            else:
                own = seen.window.new_ones(B, S, T)
            n = wk.size(3)
            if ok is None:
                ok = seen.window.new_ones(B, S, n)
            if not post:
                # Only earlier glimpses may enter a provisional motor.
                j = n - seen.tokens + M.N
                ok = ok.clone()
                ok[:, :, j : j + M.G] = False
            mask = torch.cat([ok, own], 2)[:, :, None, None, :]
            x = x + gate * block.attn.attend(q, torch.cat([wk.to(k.dtype), k], 3), torch.cat([wv.to(v.dtype), v], 3), mask)
            if str(i) in self.asks:
                x = x + self.asks[str(i)](
                    x.reshape(B * S, 1, T, -1), there, given[:, int(post) : int(post) + 1], mem[2], *mem[:2], collect
                ).reshape_as(x)
            x = x + gate2 * block.mlp(block.n2(x) * (1 + scale2) + shift2)
        return x

    def prepare(self, f, seen, mem, past=None, collect=None):
        """Uses only prior belief, allowed rows and pre-crop world features.

        The interface takes the common observed tape, but computes no post-crop
        state. This is also callable before an eye has chosen a crop.
        """
        # The pilot's feature encoder treats the two rows identically. Mask the
        # second with the prior here to make the causal interface explicit.
        before = MO.Seen(**{**seen.__dict__, "after": seen.before})
        h, given, there = self.seed(f, before)
        depth = 4 if CONFIG[self.kind][0] == "split" else 8
        start = h[:, :, 0]
        saved = {}
        plan = self.stage(start, 0, depth, False, before, there, given, mem, past or {}, saved, collect)
        return plan, start, saved

    def complete(self, f, seen, mem, first, past=None, collect=None):
        """Use the observed crop and posterior exactly once as inputs to the second stage."""
        shape, head = CONFIG[self.kind]
        before, old, saved = first
        if shape == "early":
            return before, saved
        h, given, there = self.seed(f, seen)
        start = h[:, :, 1]
        if shape in ("carry", "split"):
            start = before + (start - old)
        out = self.stage(start, 4 if shape == "split" else 0, 8, True, seen, there, given, mem, past or {}, saved, collect)
        return out, saved

    def decide(self, f, seen, mem, past=None, collect=None, transform=None):
        shape, head = CONFIG[self.kind]
        h, given, there = self.seed(f, seen)
        if shape == "pilot":
            # The real two-stream checkpoint implementation issues an SDPA
            # over a single joint mask. Preserve this exact control as well
            # as the two calls to stage() run by the other organizations.
            old = None
            temporal = [i for i, l in enumerate(self.layers) if l.temporal]
            if past:
                old = [tuple(torch.cat([a, b], 3) for a, b in zip(past[i, False], past[i, True])) for i in temporal]
            hidden, following = self.think(h, seen, there, given, mem, old, collect)
            states = {
                (i, b): tuple(z[:, :, :, self.T * int(b) : self.T * (1 + int(b))].contiguous() for z in pair)
                for i, pair in zip(temporal, following)
                for b in [False, True]
            }
            provisional, after = hidden.unbind(2)
            if transform is not None:
                provisional = transform(provisional)
            x = provisional[:, :, 0]
            final = after[:, :, 0]
            logits = self.out(self.norm(x + self.correct(final))).float()
            return Decision(logits, self.out(self.norm(x)).float(), states, provisional, after)
        prior, post = h.unbind(2)
        state = {}
        past = past or {}
        if shape != "late":
            provisional = self.stage(prior, 0, 4 if shape == "split" else 8, False, seen, there, given, mem, past, state, collect)
        else:
            provisional = None
        if transform is not None and provisional is not None:
            provisional = transform(provisional)
        if shape in ("carry", "split"):
            # Same prior + the change in the input. The common starting
            # embedding, constant goal and the current observation cancel.
            post = provisional + (post - prior)
        if shape != "early":
            after = self.stage(post, 4 if shape == "split" else 0, 8, True, seen, there, given, mem, past, state, collect)
        else:
            after = provisional
        if shape == "late":
            provisional = after
        q = provisional[:, :, 0]
        final = after[:, :, 0]
        # In direct mode the zero-initialized matrix is part of the final
        # classifier. This matches the number of trained parameters.
        base = q if head == "residual" else final
        answer = self.out(self.norm(base + self.correct(final))).float()
        return Decision(answer, self.out(self.norm(q)).float(), state, provisional, after)

    def evaluate(self, f, store, seen, past=None, draw=None, every=False, transform=None, collect=None):
        mem = self.remember(f, store, seen, draw=draw, every=every)
        return self.decide(f, seen, mem, past, collect, transform)

    def forward(self, f, store, seen, past=None, draw=None, every=False):
        r = self.evaluate(f, store, seen, past, draw, every)
        return r.logits, r.early, r.memory
