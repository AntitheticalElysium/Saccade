"""Store features are appended once. Reliability, when used, is a score input at read time."""

from fast import *
import joint as J


class Live(Fast):
    def __init__(self, m, db, xs, ts, fix, how="on", new=0, kind="reference"):
        super().__init__(m, db, xs, ts, fix, how, new)
        self.db = db
        self.kind = kind
        self.fired = []

    def compute(self, x, s):
        h = self.head
        a = x[:, :, h.slots].float().flatten(0, 2)
        q = h.query(a)
        null = h.miss(q)
        if self.kind in ("ramp", "scored", "constant"):
            # Store only a new derived projection. The sensed columns remain available.
            old = self.n - self.new
            pick = slice(-self.new, None)
            assert s not in self.fired
            values = self.mem.value(s, x[:, pick, : M.NT].detach(), self.fix[:, pick])
            stored = values.unflatten(-1, (82, 16))[:, :, h.slots].to(torch.float16)
            # Mutating the preallocated, detached projection cache does not retain future graphs.
            with torch.no_grad():
                self.db.rows["sensory"][:, old:, :, s].copy_(stored)
            val = torch.cat([self.db.rows["sensory"][:, :old, :, s], stored], 1).reshape(-1, 16)
            if self.kind == "ramp":
                if s == 0:
                    self.db.rows["quality"][:, old:] = self.scale[:, pick].detach().float().log()
                self.conf = self.db.rows["quality"].flatten()
            self.fired.append(s)
        else:
            val = self.value[:, s]
            if self.kind == "projection":
                self.conf = self.db.rows["quality"].flatten()
        y = apply(h, q, null, self.key, val, self.index, h.sim, self.conf, self.steps, self.new, self.n)
        out = torch.einsum("chj,hkj->ck", y, h.output[s])
        buf = out.new_zeros((*self.fix.shape[:2], M.NT, 16))
        buf[:, :, h.slots] = out.view(*self.fix.shape[:2], N, 16)
        return buf


def initialize(m, db, xs, ts, fix, kind, how="on"):
    # Number of new frames is the chunk width minus prefix; the acquisition pass has zero commits.
    return Live(m, db, xs, ts, fix, how, ts.shape[1] - P, kind)


def add_sensory(m, ctx, actual, c, prefix, kind):
    with T.autocast(dev, m.cfg):
        ctx["visual_key"] = m.visual.key_at(
            actual, {k: c[k][:, prefix:] for k in ("motion", "prev_action")}
        ).half()
    if kind == "reference":
        return
    ctx["sensory"] = actual.p.new_zeros((*actual.p.shape[:2], N, 4, 16), dtype=torch.float16)
    ctx["quality"] = actual.p.new_zeros(actual.p.shape[:2])


def trainstep(m, lanes, st, L, boot, k, kind):
    c, per = batch(lanes, st.db.t, L)
    m.perception.tokens = per
    ctx = connect(m, c, per, st.db, P, "on")
    if kind == "reference":
        ts = spatial(m, per, c, ctx, lanes, P)
    else:
        fresh = M.Percept(*(a[:, P:] for a in per.parts()), per.fix[:, P:])
        add_sensory(m, ctx.columns, fresh, c, P, kind)
        ts = np.broadcast_to(np.arange(st.db.t - P, st.db.t + L), (len(lanes), L + P))

    def attach(*unused):
        assert st.db.t == ts[0, -1] + 1
        ctx.reads = initialize(m, st.db, lanes, ts, per.fix, kind)
        return ctx.reads

    m.denoiser.place.run = attach
    terms, carry, buf, record, _ = T.p1_losses(
        m, c, st.carry, st.cache, None, m.cfg, boot, k, None, st.record, None, {}
    )
    if kind != "reference":
        assert ctx.reads.fired == list(range(4))
    st.cache = buf.detach().clone()
    st.record = record.detach().clone()
    st.carry = tuple(M.Mamba3Carry(*(getattr(v, f.name).detach().clone() for f in fields(v))) for v in carry)
    return terms


def fixed_lane(*args, mode="same", **kw):
    x = lane(*args, **kw)
    # The index in the time trials only uses motion increments and the assumed reset contract.
    # Reset to a new frame or to the known origin; neither calls the simulator's position check.
    z = x.z
    z["anchor"] = np.full(x.n, mode == "same")
    pos = z["delta"].astype("i4").cumsum(0)
    z["position"] = pos - pos[x.ix.first]
    x.ix = index(z)
    return x
