"""Readers for this run. The new reader lets the request, formed from the consumer's hidden state, decide how
much the stored belief counts. Phase 2's harness and the capability reader's heads are reused unchanged."""

import sys
import data_dir as D

sys.path.insert(0, str(D.PHASE2))
sys.path.insert(1, str(D.OLD))
D.links()

import yaml  # noqa: E402
import layout  # noqa: E402
import reader as R  # noqa: E402

R.RUN = D.DATA  # worlds 0-215 linked from Phase 2, 216-311 fresh
layout.RUN = D.DATA
import heads as OLD  # noqa: E402  capability reader (Capable, stick)
from reader import torch, nn  # noqa: E402

CFG = yaml.safe_load((D.HERE / "config.yaml").read_text())
RUN = D.HERE / "run"


class RequestContext(OLD.Capable):
    """Per head: q_s(h).k_s(e)/sqrt(16) + q_c(h).k_c(b)/sqrt(8). The sensory part is the capability reader's
    (built by the parent with belief=False, so shared modules start identical to the no-belief arm)."""

    def __init__(self, softmax_heads, belief):
        super().__init__(softmax_heads, belief=False)
        self.with_belief = belief
        self.dc = CFG["reader"]["context_head_dim"]
        if belief:
            self.belief_key = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, self.H * self.dc))
            self.belief_query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, self.H * self.dc))

    def inputs(self, f, query_context=None, history=None, off=False, context_events=None):
        super().inputs(f, None, history=history)
        f.ck = None
        f.terms = []
        if self.with_belief and not off:
            src = f.event if context_events is None else context_events
            f.ck = self.belief_key(f.x.bp[src].float()).float()

    def retrieve(self, f, xh, i):
        h = xh[:, 0, f.x.slots]
        if hasattr(f, "blind_queries"):
            h = f.blind_queries[i]
        q = self.query(h.float()).flatten(0, 1)
        z = (f.keys.view(-1, self.H, self.d) * q.view(-1, self.H, self.d)[f.col]).sum(-1) / self.d**0.5
        zc = torch.zeros_like(z)
        if f.ck is not None:
            qc = self.belief_query(h.float()).flatten(0, 1)
            zc = (f.ck.view(-1, self.H, self.dc) * qc.view(-1, self.H, self.dc)[f.col]).sum(-1) / self.dc**0.5
        f.terms.append((z.detach().abs().mean(1), zc.detach().abs().mean(1)))
        z = z + zc
        if hasattr(f, "force"):
            z = z.masked_fill(f.force[:, None], 30.0)
        if hasattr(f, "deny"):
            z = z.masked_fill(f.deny[:, None], -torch.inf)
        miss = self.miss(q).float()
        ws, ns = [], []
        for k in range(self.H):
            w, n = R.softmax(f, z[:, k], miss[:, k]) if k < self.soft else OLD.stick(f, z[:, k])
            ws.append(w)
            ns.append(n)
        W, N = torch.stack(ws, 1), torch.stack(ns, 1)
        vec = f.x.val[f.event, f.origin, i].float()
        read = R.add(f, (W[:, :, None] * vec[:, None, :]).flatten(1)).view(-1, self.H, 16)
        out = torch.einsum("chj,hkj->ck", read, self.output[i])
        f.blend.append((W.mean(1), N.mean(1)))
        f.heads.append((W.detach(), N.detach()))
        return out.float()


class CapableProbe(OLD.Capable):
    """The capability reader with Codex's separate removals (evaluation only):
    off='query' drops the incoming belief from the request; off='key' drops the stored belief from the keys."""

    def inputs(self, f, query_context, history=None, off=False, context_events=None):
        x = f.x
        evt, slot = (f.evt, f.slot) if history is None else history
        local = torch.cat([x.p[evt, slot].float(), x.cond[evt], x.look[evt, slot, None], self.where(slot)], 1)
        relative = torch.stack([f.age.log(), (f.scale - 0.8) * 5], 1)
        keys = self.key(local) + self.clock(relative)
        f.qc = None
        src = evt if context_events is None else context_events
        if off in (False, "query"):
            keys = keys + self.ckey(self.context(x.bp[src].float()))
        if off in (False, "key"):
            f.qc = self.cquery(self.context(query_context.float()))
        f.keys = keys.float()
        f.event, f.origin = evt, slot
        f.blend, f.heads, f.start = [], [], None


def build(name, seed):
    a = CFG["arms"][name]
    torch.manual_seed(seed)
    return RequestContext(a["softmax_heads"], a["belief"]).to(R.DEV)


def previous(seed):
    """The capability reader's trained arms (20261218_capability_reader, 3c646e5e)."""
    ck = torch.load(OLD.RUN / f"final{seed}.pt", map_location=R.DEV, weights_only=True)
    out = {}
    for name, cls in [("capable", CapableProbe), ("no_belief", OLD.Capable)]:
        a = OLD.CFG["arms"][name]
        torch.manual_seed(seed)
        net = cls(a["softmax_heads"], a["belief"]).to(R.DEV)
        net.load_state_dict(ck[name])
        out["prev_" + name] = net.eval().requires_grad_(False)
    return out
