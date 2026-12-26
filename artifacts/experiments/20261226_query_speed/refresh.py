"""Optional intervention for long chunks only, orthogonal to the matched speed claim.
See REFRESH.md. Use the sensor stream exactly once, at four publication times.
"""

import torch, inspect
from base import M, TR
from saccade import gaze_credit as GC
from variants import replacement


class Writes:
    """Build only the moment part needed by Mamba. The full writer remains authoritative."""

    @torch.no_grad()
    def __init__(self, model, coarse, light, c, prefix, micro=None):
        place = model.denoiser.place
        self.fields = place.fields
        self.model, self.mind, self.c, self.prefix = model, model.belief.recollection, c, prefix
        b, n = coarse.shape[:2]
        micro = micro or b
        seq = []
        for i in range(0, b, micro):
            sl = slice(i, i + micro)
            p = M.Percept(coarse[sl], None, light[sl], None)
            q = {k: x[sl] for k, x in c.items()}
            empty = p.p.new_zeros(*p.p.shape[:2], self.fields.moments["belief"])
            delta = p.p.new_zeros(*p.p.shape[:2], self.fields.moments["surprised"])
            # Placeholder for the unknown fields. Replaced below before each new read.
            seq.append(place.organs(p, q, prefix, empty, delta))
        self.codes, self.there = [{k: torch.cat([part[j][k] for part in seq]) for k in self.fields.moments} for j in range(2)]

    def append(self, lo, h, prior, inplace=False):
        """h stores percept/action pairs over the most recently completed part."""
        p = self.prefix
        n = h.shape[1] // 2
        end = lo + n
        assert end < self.c["first"].shape[1] - p
        st = slice(lo, end)
        after = slice(lo + 1 + p, end + 1 + p)
        live = self.c["world"][:, lo + p : end + p]
        valid = self.c["valid"][:, lo + p : end + p]
        with torch.no_grad():
            # Even the very last action can be settled because we are about
            # to observe the first frame of the following block.
            surprise = self.model.outcome.surprise(
                h[:, 1::2].detach(), self.c["reward"][:, after], self.c["terminated"][:, after]
            )
            rows = {k: x[:, st] for k, x in self.codes.items()}
            rows.update(belief=h[:, ::2].detach(), surprised=surprise)
            rows = {k: x.to(torch.float16) for k, x in rows.items()}
            there = {k: x[:, st] for k, x in self.there.items()}
            legal = valid & (live == live[:, -1:]) & (live >= 0)
            idx = prior.now[:, None] + torch.arange(-n, 0, device=h.device)
            born = torch.where(legal, idx, -1)
        f = self.fields
        with f.asked_by("mamba"), torch.autocast(h.device.type, enabled=False):
            z = f.whole(rows, there)
            keys = f.moment(rows, there, z)
            values = self.mind.view(z)
        if inplace:
            assert not torch.is_grad_enabled()
            for table, add in ((prior.key, keys), (prior.what, values)):
                table.scatter_(1, idx[..., None].expand_as(add), add)
            prior.born.scatter_(1, idx, born)
            return prior
        return M.Past(
            torch.cat([prior.key, keys], 1), torch.cat([prior.what, values], 1), torch.cat([prior.born, born], 1), prior.now
        )


class Interval:
    """Same parameters and input projections. The detached outcome pass
    reuses the published keys from the main pass, as it reuses the past."""

    def __init__(self, model, pc, c, prefix, step=64):
        self.model, self.step = model, step
        self.writer = Writes(model, pc.p, pc.v, c, prefix)
        self.banks = []

    def __call__(self, x, carry, seq, fresh, detach=False):
        first = not self.banks
        pieces = []
        b = self.model.belief
        for i, a in enumerate(range(0, x.shape[1] // 2, self.step)):
            if first:
                self.banks.append(carry[-1])
            else:
                carry = (*carry[:-1], self.banks[i])
            r = slice(a, a + self.step)
            tokens = slice(2 * a, 2 * (a + self.step))
            local = seq[:, tokens] - (seq[:, 2 * a - 1 : 2 * a] if a else 0)
            y, carry = b(x[:, tokens], carry, local, fresh=fresh[:, r])
            pieces.append(y)
            if tokens.stop < x.shape[1]:
                past = self.writer.append(a, y, carry[-1]) if first else self.banks[i + 1]
                state = carry[:-1]
                if detach:
                    state = tuple(type(s)(*(x.detach() for x in vars(s).values())) for s in state)
                carry = (*state, past)
        return torch.cat(pieces, 1), carry


def modify_training(use, record=False):
    edits = [
        (
            "        def believe(percept):",
            "        interval=Interval(model,Pc,t,P) if L-P>64 else model.belief\n        def believe(percept):",
        ),
        ("y, after = model.belief(x, carry, seq, fresh=fresh)", "y, after = interval(x, carry, seq, fresh=fresh)"),
    ]
    if record:
        edits.append(
            (
                "memory, hid = (model.belief.memory(b_pred), rin), []",
                "memory, hid = (model.belief.memory(b_pred), model.denoiser.record_read(rin)), []",
            )
        )
    use(TR, "p1_losses", replacement(TR.p1_losses, edits, Interval=Interval))
    # The generated maze arm predates the backward-only correction in
    # canonical Saccade (b18143be). Preserve the full carried phase gradient.
    fp = M.FunctionalMamba3.forward
    if fp.__module__ == M.__name__ and "y, angle, ssm, k, v = mamba3_siso_combined(" in inspect.getsource(fp):
        use(
            M.FunctionalMamba3,
            "forward",
            replacement(
                fp,
                [
                    ("y, angle, ssm, k, v = mamba3_siso_combined(", "y, kernel_angle, ssm, k, v = mamba3_siso_combined("),
                    (
                        "        return c.out_proj(y.to(x.dtype)), Mamba3Carry(",
                        """        if torch.is_grad_enabled() and kernel_angle.requires_grad:
            endpoint = kernel_angle.float()
            angle = angle + (endpoint - endpoint.detach())
        return c.out_proj(y.to(x.dtype)), Mamba3Carry(""",
                    ),
                ],
            ),
        )


def observe(self, p, v, data, pre, audit):
    if p.shape[1] - pre <= 64 or not isinstance(audit, GC.Credit):
        return None
    cfg = audit.chunk
    clock = torch.as_tensor(cfg["ts"], device=p.device)
    fields = dict(data, ts=clock)
    return Writes(self.model, p[:, pre:], v[:, pre:], fields, pre, micro=getattr(self, "_qs_group", 2))


def eye_edits():
    step = [
        ("return look,prob,z[:,1],state,feature", "return look,prob,z[:,1],state,feature,z[:,0]"),
        ("        return self.output\n", "        self._qs_state=self.output[-1]\n        return self.output[:-1]\n"),
    ]
    rollout = [
        (
            "        selected,probability=[],[]",
            """        ledger=observe(self,p,v,data,pre,audit)
        log_of_states=[]
        selected,probability=[],[]""",
        ),
        (
            "                selected.append(look.clone())",
            """                if ledger is not None and (t-pre)//64 < (p.shape[1]-pre-1)//64:
                    source=small if small is not None and t not in sites else self
                    log_of_states.extend((source._qs_state.clone(),pred.clone()))
                    if (t-pre+1)%64==0:
                        ledger.append(t-pre-63,torch.stack(log_of_states,1),carry[-1],inplace=True)
                        log_of_states.clear()
                selected.append(look.clone())""",
        ),
    ]
    return step, rollout
