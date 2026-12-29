"""Reversible, process-local runtime options for the query pilot.

The install context is confined to an isolated learner. Its purpose is
to measure implementation alternatives against the exact active sources.
No method is written to the pilot directory or to the canonical package.
"""

import inspect, contextlib, textwrap, functools
from unittest.mock import patch
from base import M, MO, AS, TR, MAZE, torch
import torch.nn.functional as F


def replacement(func, edits, **environment):
    """Assert each integration point, then make a local variant of a trainer method."""
    f = inspect.unwrap(func)
    source = inspect.getsource(f)
    for old, new in edits:
        assert source.count(old) == 1, (f.__qualname__, old, source.count(old))
        source = source.replace(old, new)
    ctx = {**f.__globals__, **environment}
    exec(compile(textwrap.dedent(source), "<benchmark " + f.__qualname__ + ">", "exec"), ctx)
    return ctx[f.__name__]


class Captured(Exception):
    """The motor consumes the final keys and values, nothing after that."""


class Tap:
    active = None

    def __enter__(self):
        assert Tap.active is None
        self.heard = []
        Tap.active = self
        return self

    def __exit__(self, exc, val, tb):
        Tap.active = None
        return exc is Captured

    @classmethod
    def kv(cls, k, v):
        if cls.active is None:
            return
        # look_on indexes the entries for the second group of each layer
        cls.active.heard.extend((None, (k, v)))
        if len(cls.active.heard) == 16:
            raise Captured


def tap_edits():
    return [
        (
            "                sdpa = lambda qq, kk, vv:",
            "                Tap.kv(k.flatten(0,1), v.flatten(0,1))\n                sdpa = lambda qq, kk, vv:",
        )
    ]


def tap_time():
    return [
        (
            "            token = torch.arange((w + 1) * n, device=h.device)",
            "            Tap.kv(kw, vw)\n            token = torch.arange((w + 1) * n, device=h.device)",
        )
    ]


def mark_init(old):
    def init(self, mem, store, lane, row, pos, world, life, stop, fix=None, key=None):
        old(self, mem, store, lane, row, pos, world, life, stop, fix, key)
        if key is not None:
            store._training_index = (self.index, lane.shape, store.t, stop)

    return init


def look_from_index(mem, store, lane, row, pos, world, life, stop):
    if not hasattr(store, "_training_index"):
        return M.PlaceRun(mem, store, lane, row, pos, world, life, stop)
    index, shape, begin, end = store._training_index
    (B, L), S = lane.shape, len(store.slots)
    assert B <= shape[0] and L == shape[1] and begin == store.t and end == stop
    # Only called for the first contiguous streams of this microbatch.
    # 'where', spans and all source ids are in the very same coordinate frame.
    src, where, spans, pair = index
    out = M.PlaceRun.__new__(M.PlaceRun)
    M.PlaceReads.__init__(out, mem, {})
    out.store, out.fix, out.key = store, None, None
    out.index = (src, where[: B * L], spans[: B * L * S], pair)
    return out


def merged(self, h, there, given=None):
    """Concatenate the linear maps, no change to their weights or learned scales."""
    with torch.autocast("cuda", enabled=False):
        s = self.norm(h.float())
        w = torch.cat([l.weight for l in (self.wish, self.lean, self.sharp, self.fresh, self.none)])
        y, lean, sharp, fresh, none = F.linear(s, w).split((self.wish.out_features, self.H * self.P, self.H, self.H, self.H), -1)
        y = y if self.one else y.unflatten(-1, (self.H, self.D))
        if given is not None:
            y = y + (given if self.one else given.unsqueeze(-2)).float()
        y = torch.cat(
            [
                AS.unit(z.unflatten(-1, (c, n))).flatten(-2)
                for z, (n, c) in zip(y.split([n * c for n, c in self.runs], -1), self.runs)
            ],
            -1,
        )
        lean = (self.lean0 + lean.unflatten(-1, (self.H, self.P))).masked_fill(~there, -torch.inf)
        count = lean.softmax(-1) * (self.sharp0 + sharp).clamp(max=6.0).exp()[..., None]
        return y, count, (self.fresh0 + fresh).clamp(max=5.0).exp(), self.none0 + none


def stat(self, name, x, there=None):
    if not self.watching:
        return
    x = x.float().flatten(0, -2) if there is None else x.float()[there]
    if not len(x):
        return
    mean, var = getattr(self, "mean_" + name), getattr(self, "var_" + name)
    # The first observation may be late. Never branch on a CUDA scalar per field per batch.
    initial = var.isnan().any()
    m = x.mean(0)
    v = (x - torch.where(initial, m, mean)).square().mean(0)
    mean.copy_(torch.where(initial, m, mean.lerp(m, self.rate)))
    var.copy_(torch.where(initial, v, var.lerp(v, self.rate)))


def lazy(ctrl, chunk, frames, model, store):
    # Only used when controller.prepare will not run the belief pass.
    f = ctrl.settings
    a = frames - int(f["label_after_frames"])
    step = int(f["label_interval"])
    n = int(chunk["valid"][:, ctrl.context :].sum())
    if ctrl.served_version or max(a + n, 0) // step > max(a, 0) // step:
        return model.belief.recollection.past(store, model.belief.recollection.room)
    return None


def flags(tag):
    return set(tag.split("+")) - {"base", ""}


@contextlib.contextmanager
def install(tag):
    opts = flags(tag)
    with contextlib.ExitStack() as s:

        def use(obj, k, x):
            s.enter_context(patch.object(obj, k, x))

        if "reuse" in opts:
            use(M.PlaceRun, "__init__", mark_init(M.PlaceRun.__init__))
            use(
                MO,
                "look_on",
                replacement(MO.look_on, [("run = M.PlaceRun(", "run = look_from_index(")], look_from_index=look_from_index),
            )
        if "bmm" in opts:
            use(
                M.Recollection,
                "ask",
                replacement(
                    M.Recollection.ask,
                    [("w @ what[:, None]", "torch.bmm(w.flatten(1,2),what).unflatten(1,(w.shape[1],w.shape[2]))")],
                ),
            )
        if "merge" in opts:
            use(AS.Question, "forward", merged)
        if "stat" in opts:
            use(AS.Fields, "observe", torch.no_grad()(stat))
        if "refresh" in opts:
            from refresh import modify_training

            modify_training(use, "record" in opts)
        if "record" in opts and "refresh" not in opts:
            use(
                TR,
                "p1_losses",
                replacement(
                    TR.p1_losses,
                    [
                        (
                            "memory, hid = (model.belief.memory(b_pred), rin), []",
                            "memory, hid = (model.belief.memory(b_pred), model.denoiser.record_read(rin)), []",
                        )
                    ],
                ),
            )
        if "record" in opts:
            use(
                M.Denoiser,
                "embed",
                replacement(
                    M.Denoiser.embed,
                    [
                        (
                            "self.record_read(record).to(pt.dtype)",
                            "(record if record.shape[-1]==self.W and self.record_read[0].in_features!=self.W else self.record_read(record)).to(pt.dtype)",
                        )
                    ],
                ),
            )
        if "foreach" in opts:
            ex = inspect.getsource(MO.Watcher.learn)
            a = ex.index("                for g, new in zip(got, torch.autograd.grad(")
            b = ex.index("                for kv, new in zip(", a)
            d = ex.index("        for g, new in zip(self.grads, got):")
            use(
                MO.Watcher,
                "learn",
                replacement(
                    MO.Watcher.learn,
                    [
                        (
                            ex[a:b],
                            """                gs=torch.autograd.grad(loss * share,self.params+self.views,allow_unused=True)
                old,add=zip(*[(g,x) for g,x in zip(got,gs) if x is not None])
                torch._foreach_add_(old,add)
""",
                        ),
                        (
                            ex[d:],
                            """        torch._foreach_div_(got,micro*self.balance.log_sigma.exp()[0])
        torch._foreach_add_(self.grads,got)
""",
                        ),
                    ],
                ),
            )
        if "rng" in opts:
            use(M, "checkpoint", functools.partial(M.checkpoint, preserve_rng_state=False))
        if "adam" in opts:
            use(torch.optim, "AdamW", functools.partial(torch.optim.AdamW, fused=True))
        if "taps" in opts:
            use(MO, "Listen", Tap)
            if "spatial" in opts:
                import spatial

                use(
                    M.Block,
                    "forward",
                    replacement(M.Block.forward, tap_edits() + spatial.edits(), Tap=Tap, Branch=spatial.Branch),
                )
            else:
                use(M.Block, "forward", replacement(M.Block.forward, tap_edits(), Tap=Tap))
        elif "spatial" in opts:
            import spatial

            use(M.Block, "forward", replacement(M.Block.forward, spatial.edits(), Branch=spatial.Branch))
        dt = tap_time() if "taps" in opts else []
        if "unified" in opts:
            from temporal import merged as combined_time

            assert "taps" in opts
            dt += combined_time()
        if "stride" in opts:
            import temporal

            assert "dual" in opts
            use(temporal, "STRIDED", True)
        if "dual" in opts:
            from temporal import changes

            ds, env = changes()
            assert "unified" not in opts and "rot" not in opts
            use(M.Block, "dense_time", replacement(M.Block.dense_time, dt + ds, Tap=Tap, **env))
        elif "rot" in opts and MAZE:
            from rotating import rotary_edits

            ds, env = rotary_edits()
            use(M.Block, "dense_time", replacement(M.Block.dense_time, dt + ds, Tap=Tap, **env))
        elif dt:
            use(M.Block, "dense_time", replacement(M.Block.dense_time, dt, Tap=Tap))
        if "points" in opts and MAZE:
            import projection

            use(M.PlaceStore, "candidates", projection.fast(M.PlaceStore.candidates))
        if "tile" in opts:
            from tile import learn, motor_access, motor_info

            use(MO.Motor, "remember", motor_access(MO.Motor.remember))
            use(MO.Motor, "forward", motor_info(MO.Motor.forward))
            use(MO.Watcher, "learn", learn)
        if "pack" in opts:
            import packing

            use(MO.Motor, "remember", packing.install(MO.Motor.remember, "panels" in opts, "redo" in opts))
            if "panels" in opts:
                use(MO.Ask, "forward", packing.access)
        if "compact" in opts:
            import packing, compact

            use(MO.Motor, "remember", packing.install(MO.Motor.remember, "compact", "redo" in opts))
            use(MO.Ask, "forward", compact.lookup)
        if "speed" in opts:
            import tuning

            tuning.install(use)
        if "warp" in opts:
            import warp

            use(AS, "_recall", warp.Run(AS._recall))
        if "fixed" in opts:
            import key_once

            key_once.freeze(use)
        if "shadow" in opts or "refresh" in opts:
            import shadow

            shadow.changes(use, "shadow" in opts, "refresh" in opts)
        if "form" in opts:
            import form

            form.install(use)
        known = {
            "form",
            "world",
            "spatial",
            "stride",
            "refresh",
            "shadow",
            "record",
            "foreach",
            "fixed",
            "warp",
            "reuse",
            "bmm",
            "merge",
            "stat",
            "lazy",
            "taps",
            "rot",
            "adam",
            "points",
            "tile",
            "pack",
            "panels",
            "redo",
            "compact",
            "speed",
            "unified",
            "dual",
            "rng",
        }
        assert not opts - known, opts - known
        yield
