"""Pass position explicitly through AP1's existing chunk, bootstrap, eye and streaming calls.
Only the temporal rotary angles change. Bind the source copies within the experiment process.
"""

from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import inspect
import textwrap

import torch
from saccade import gaze_credit as GC, model as M, predictive_eye as PE, train as T


def position_of(read):
    if hasattr(read, "pos"):
        return read.pos
    if hasattr(read, "frame"):
        return read.frame[0]
    raise RuntimeError("A spatial-temporal read needs its committed position")


def with_position(read, position):
    if read is None:
        read = M.PlaceReads(None, {})
        read.no_store = True
    read.pos = position
    return read


def temporal(den, time, fix, position, glimpse=False):
    """The same temporal and place phases in a stream and in training chunks."""
    loc = den.place.location
    phi = loc.phase(position)[..., 16:]
    cells = M.window(fix)
    ids = cells if glimpse else torch.arange(M.N, device=position.device)
    space = (phi[:, :, None, :] + loc.psi[ids][..., 16:]) * loc.world[ids][..., None]
    if not glimpse:
        fine = space.gather(2, cells[..., None].expand(-1, -1, -1, 16))
        space = torch.cat([space, fine, space.new_zeros(*position.shape[:2], 1 + den.K, 16)], 2)
    time = time.expand(*position.shape[:2], -1)[:, :, :16]
    return torch.cat([time[:, :, None].expand(-1, -1, space.shape[2], -1), space], -1)


def rewrite(fn, changes, extra=None):
    source = textwrap.dedent(inspect.getsource(fn))
    for old, new, number in changes:
        if source.count(old) != number:
            raise ValueError((fn.__name__, old, number, source.count(old)))
        source = source.replace(old, new)
    ns = dict(
        inspect.unwrap(fn).__globals__,
        temporal=temporal,
        position_of=position_of,
        with_position=with_position,
    )
    ns.update(extra or {})
    exec(compile(source, "<spatial " + fn.__name__ + ">", "exec"), ns)
    return ns[fn.__name__]


@contextmanager
def installed():
    # Avoid a mutable "current position" on the denoiser. Checkpointed blocks capture
    # the exact angles of their own call, even after the two teacher sub-batches run.
    with ExitStack() as patches:

        def replace(module, fn, edits, extra=None):
            new = rewrite(getattr(module, fn), edits, extra)
            patches.enter_context(patch.object(module, fn, new))
            return new

        replace(M.Block, "dense_time", [("ang[:, :, None].expand(-1, -1, h.shape[2], -1)", "ang", 1)])
        replace(
            M.PlaceReads,
            "teacher",
            [
                (
                    "return PlaceReads(self.mem, {s: r[rows].detach() for s, r in self.reads.items()})",
                    "return with_position(PlaceReads(self.mem, {s: r[rows].detach() for s, r in self.reads.items()}),position_of(self)[rows])",
                    1,
                )
            ],
        )
        replace(
            M.Denoiser,
            "forward",
            [
                (
                    "    for i, blk in enumerate(self.blocks):",
                    "    ang_t=temporal(self,ang_t,fix,position_of(place))\n    for i, blk in enumerate(self.blocks):",
                    1,
                ),
                ("ang_t.expand(tok.shape[0], -1, -1)", "ang_t", 1),
            ],
        )
        for method in ("step", "glimpse_step"):
            marker = "    for n, blk in enumerate(self.blocks):"
            replace(
                M.Denoiser,
                method,
                [
                    (
                        marker,
                        "    ang_t=temporal(self,ang_t,fix,position_of(place),"
                        + str(method == "glimpse_step")
                        + ")\n"
                        + marker,
                        1,
                    ),
                    (
                        "hook = None if place is None else",
                        'hook = None if getattr(place,"no_store",False) else',
                        1,
                    ),
                ],
            )
        prefix = replace(
            GC,
            "prefix_cache",
            [
                ("pa,mem,fix,reads):", "pa,mem,fix,reads,positions):", 1),
                ("    kv=[]", "    angle=temporal(den,angle,fix,positions)\n    kv=[]", 1),
                ("angle.expand(len(code),-1,-1)", "angle", 1),
            ],
        )
        scores = replace(
            GC,
            "scores",
            [
                (
                    "    _,kv=den.step",
                    '    now=with_position(now,data["position"][r,tt,None])\n    _,kv=den.step',
                    1,
                ),
                (
                    "    pred=den.step",
                    '    following=with_position(following,data["position"][r,tt+1,None])\n    pred=den.step',
                    1,
                ),
            ],
        )
        replace(
            GC.Credit,
            "score",
            [
                (
                    '("frames","prev_action","reward","terminated","action")',
                    '("frames","prev_action","reward","terminated","action","position")',
                    1,
                ),
                ("fix[:,:8],pr)", 'fix[:,:8],pr,data["position"][:,:8])', 1),
            ],
            dict(prefix_cache=prefix, scores=scores),
        )
        replace(
            PE,
            "qualify",
            [
                ("D.gather(episodes,recs)", 'D.gather(episodes,recs,sensor=cfg["memory"]["sensor"])', 1),
                ("reads[:,past]),xy,None)", 'reads[:,past]),xy,None,d["position"][:,past])', 1),
            ],
        )
        replace(
            T,
            "_monitor",
            [
                (
                    "place=M.PlaceReads(place, {s_: rep(r) for s_, r in reads.items()}) if place else None",
                    'place=with_position(M.PlaceReads(place,{s_:rep(r) for s_,r in reads.items()}),rep(c["position"]))',
                    1,
                )
            ],
        )
        yield
