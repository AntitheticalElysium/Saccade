"""The reader with the given capabilities, inside Phase 2's harness. Same evidence, candidates, values,
injection and decoder as Phase 2; only access differs. No labels enter these operations."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent / "20261218_phase2"
sys.path.insert(0, str(PHASE2))

import yaml  # noqa: E402
import reader as R  # noqa: E402
from reader import torch, nn, F  # noqa: E402

CFG = yaml.safe_load((HERE / "config.yaml").read_text())
RUN = HERE / "run"


def stick(f, z):
    """Stick-breaking weights per column (Tan et al. 2024, eq. 4). Entries of a column are contiguous and
    time ascending (layout.inventory sorts by address then time), so 'more recent' = later in the segment.
    Leftover mass is the empty answer."""
    sp = F.softplus(z.double())  # -log(1 - sigmoid(z)); 0 for denied entries (z = -inf)
    c = torch.cat([sp.new_zeros(1), torch.cumsum(sp, 0)])
    end = torch.cumsum(f.count, 0)
    start = end - f.count
    after = c[end][f.col] - c[1:]  # sum over strictly more recent entries in the same column
    w = (F.logsigmoid(z.double()) - after).exp()
    left = (-(c[end] - c[start])).exp()
    return w.float(), left.float()


class Capable(nn.Module):
    def __init__(self, softmax_heads, belief):
        super().__init__()
        c = CFG["reader"]
        self.H, self.d = c["heads"], c["head_dim"]
        self.soft = softmax_heads
        self.belief = belief
        self.mode = "refine"  # Phase 2's name: each read's request comes from the current layer
        hd = self.H * self.d
        self.where = nn.Embedding(81, c["where_dim"])
        self.key = nn.Sequential(nn.Linear(16 + 30 + 1 + c["where_dim"], c["key_hidden"]), nn.SiLU(),
                                 nn.Linear(c["key_hidden"], hd))
        self.clock = nn.Sequential(nn.Linear(2, c["clock_hidden"]), nn.SiLU(), nn.Linear(c["clock_hidden"], hd))
        if belief:
            self.context = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, c["context_dim"]))
            self.ckey = nn.Linear(c["context_dim"], hd, bias=False)
            self.cquery = nn.Linear(c["context_dim"], hd, bias=False)
        self.query = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, hd))
        self.miss = nn.Linear(hd, self.H)
        # One 16x16 adapter per depth and head, identity / heads: at start the read is the heads' mean.
        self.output = nn.Parameter(torch.eye(16).repeat(4, self.H, 1, 1) / self.H)

    def inputs(self, f, query_context, history=None, off=False, context_events=None):
        """query_context: (requests, 256) belief carried by each request (zeros when cold).
        history: Phase 2's evidence transfer (content and value move, clock stays).
        context_events: which encounter's stored belief each entry carries (evaluation exchanges only)."""
        x = f.x
        evt, slot = (f.evt, f.slot) if history is None else history
        local = torch.cat([x.p[evt, slot].float(), x.cond[evt], x.look[evt, slot, None], self.where(slot)], 1)
        relative = torch.stack([f.age.log(), (f.scale - 0.8) * 5], 1)
        keys = self.key(local) + self.clock(relative)
        f.qc = None
        if self.belief and not off:
            src = evt if context_events is None else context_events
            keys = keys + self.ckey(self.context(x.bp[src].float()))
            f.qc = self.cquery(self.context(query_context.float()))
        f.keys = keys.float()
        f.event, f.origin = evt, slot
        f.blend, f.heads, f.start = [], [], None

    def retrieve(self, f, xh, i):
        h = xh[:, 0, f.x.slots]
        if hasattr(f, "blind_queries"):
            h = f.blind_queries[i]
        q = self.query(h.float())
        if f.qc is not None:
            q = q + f.qc[:, None]
        q = q.flatten(0, 1)
        z = (f.keys.view(-1, self.H, self.d) * q.view(-1, self.H, self.d)[f.col]).sum(-1) / self.d**0.5
        if hasattr(f, "force"):
            z = z.masked_fill(f.force[:, None], 30.0)
        if hasattr(f, "deny"):
            z = z.masked_fill(f.deny[:, None], -torch.inf)
        miss = self.miss(q).float()
        ws, ns = [], []
        for k in range(self.H):
            w, n = R.softmax(f, z[:, k], miss[:, k]) if k < self.soft else stick(f, z[:, k])
            ws.append(w)
            ns.append(n)
        W, N = torch.stack(ws, 1), torch.stack(ns, 1)
        vec = f.x.val[f.event, f.origin, i].float()
        read = R.add(f, (W[:, :, None] * vec[:, None, :]).flatten(1)).view(-1, self.H, 16)
        out = torch.einsum("chj,hkj->ck", read, self.output[i])
        f.blend.append((W.mean(1), N.mean(1)))
        f.heads.append((W.detach(), N.detach()))
        return out.float()


def build(name, seed):
    a = CFG["arms"][name]
    torch.manual_seed(seed)
    return Capable(a["softmax_heads"], a["belief"]).to(R.DEV)


def query_context(x, t, condition):
    if condition == "cold":
        return torch.zeros(len(t), 256, device=R.DEV)
    if condition == "drift":
        return x.bp[t - 4].float()
    return x.bp[t].float()
