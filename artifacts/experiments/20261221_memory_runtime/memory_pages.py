"""Append-only booked storage. Transfer inactive columns once. Only the new slab has an adjoint."""

from live import *
import bench


@torch.no_grad()
def initial(db, fields):
    b = len(db.ids)
    assert db.t == 0 and db.cap <= 5250 and db.cap > 0
    db.archive = []
    db.rows["quality"] = torch.zeros((b, db.cap), device=dev)
    db.rows["visual_key"] = torch.empty((b, db.cap, N, 64), device=dev, dtype=torch.float16)
    db.rows["sensory"] = torch.empty((4, b, db.cap, N, 16), device=dev, dtype=torch.float16)


def append(db, fields):
    if db.t == 0:
        initial(db, fields)
    n = fields["life"].size(1)
    b = len(db.ids)
    assert db.t + n <= db.cap and all(x.shape[:2] == (b, n) for x in fields.values())
    sl = slice(db.t, db.t + n)
    # The transferred states are retained for hypothetical future consumers.
    db.archive.append(
        {
            k: v.detach().to("cpu", non_blocking=True)
            for k, v in fields.items()
            if k not in ("sensory", "visual_key", "quality")
        }
    )
    if "visual_key" in fields:
        db.fresh = fields["visual_key"]
        db.rows["visual_key"][:, sl].copy_(db.fresh.detach())
        if "quality" not in fields:
            db.active_value = fields["sensory"]
            db.rows["sensory"][:, :, sl].copy_(db.active_value.detach().movedim(3, 0))
    db.t += n


class Booked(SpatialRun):
    def __init__(self, m, db, xs, ts, fix, kind):
        M.PlaceReads.__init__(self, m.denoiser.place, {})
        self.db, self.steps = db, ts.shape[1]
        self.fix, self.head, self.how = fix, m.visual, "on"
        self.new = self.steps - P
        assert (np.diff(ts, axis=1) == 1).all() and (ts[:, -1] == db.t - 1).all()
        self.kind = kind
        self.fired = []
        self.key = db.rows["visual_key"].view(-1, 64)
        self.index = offsets(xs, ts, db.cap)
        if not hasattr(self.head, "sim"):
            self.head.sim = similarity()
        self.conf = self.key.new_empty((0,))

    def compute(self, x, s):
        db = self.db
        h = self.head
        q = h.query(x[:, :, h.slots].float().flatten(0, 2))
        null = h.miss(q)
        if self.kind in ("ramp", "scored"):
            start = db.t - self.new
            v = self.mem.value(s, x[:, -self.new :, : M.NT].detach(), self.fix[:, -self.new :])
            value = v.unflatten(-1, (82, 16))[:, :, h.slots].half()
            db.rows["sensory"][s, :, start : db.t].copy_(value.detach())
            if self.kind == "ramp":
                if s == 0:
                    db.rows["quality"][:, start : db.t] = self.scale[:, -self.new :].detach().log()
                self.conf = db.rows["quality"].flatten()
            self.fired.append(s)
        else:
            assert self.kind == "reference"
            value = db.active_value[:, :, :, s]
        out = apply(
            h,
            q,
            null,
            self.key,
            db.rows["sensory"][s].view(-1, 16),
            self.index,
            h.sim,
            self.conf,
            self.steps,
            self.new,
            db.cap,
            db.fresh,
            value,
        )
        z = torch.einsum("chj,hkj->ck", out, h.output[s])
        result = z.new_zeros((*self.fix.shape[:2], M.NT, 16))
        result[:, :, h.slots] = z.view(*self.fix.shape[:2], N, 16)
        return result


def install():
    History.append = append
    old = History.seal

    def seal(db):
        old(db)
        db.fresh = db.active_value = None

    History.seal = seal
    # make() and train() can be executed as a script under __main__ or imported.
    for module in [bench, sys.modules["__main__"]]:
        if hasattr(module, "initialize"):
            module.initialize = Booked
