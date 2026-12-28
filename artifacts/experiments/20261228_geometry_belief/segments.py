"""CPU only. Bounded-memory reduction for whole walks. No training path."""

import torch, ctypes as ct, sys, os, time, json
import numpy as np
from contextlib import contextmanager
from unittest.mock import patch
import world_fast as WF
from world_fast import W, J, HOME
from native import OUT, M

lib = ct.CDLL(str(OUT / "segment.so")).segmented
lib.argtypes = [ct.c_int] * 14 + [ct.c_void_p] * 15
lib.restype = ct.c_int
ORIGINAL = M.AS.Recall.apply


def forward(y, count, fresh, none, lie, key, kin, val, src, where, spans, pair, quality, nt, length, *new):
    assert not new and not torch.is_grad_enabled() and pair.ndim == 2
    q, h, p = count.shape
    assert (
        fresh.shape == none.shape == (q, h)
        and lie.shape[:2] == (q, h)
        and key.shape[0] == val.shape[0]
        and y.shape == (q, key.size(1) + kin.size(1))
    )
    assert q % len(where) == 0 and quality.numel() == kin.size(0)
    assert spans.shape == (q, 2) and src.shape == (pair.size(0),)
    args = [
        q,
        h,
        p,
        nt,
        y.size(1),
        key.size(1),
        kin.size(1),
        val.size(1),
        pair.size(1),
        lie.size(2),
        q // len(where),
        len(src),
        len(key),
        len(kin),
    ]
    assert all(0 <= z < 2**29 for z in args)
    xs = [v.float().contiguous() for v in (y, count, fresh, none, lie, key, kin, val)]
    xs.extend(v.int().contiguous() for v in (src, where, spans))
    xs.extend(v.float().contiguous() for v in (pair, quality))
    xs.extend([torch.zeros(q, h, val.shape[1]), torch.zeros(q, h, lie.shape[-1])])
    assert all(v.device.type == "cpu" and v.numel() < 2**30 for v in xs)
    rc = lib(*args, *(v.data_ptr() for v in xs))
    if rc:
        raise ValueError((rc, args))
    return tuple(xs[-2:])


@contextmanager
def active(check=False):
    def pair(*v):
        base = ORIGINAL(*v)
        got = forward(*v)
        for i, (r, t) in enumerate(zip(base, got)):
            peak = float((t - r).abs().max())
            rel = float((t - r).norm() / r.norm().clamp_min(0.0001))
            if peak >= 0.001 and rel >= 0.0001:
                raise ValueError((i, peak, rel))
            gaps.append((i, peak, rel))
        return got

    gaps = []
    with (
        patch.object(M.AS.Recall, "apply", staticmethod(pair if check else forward)),
        patch.object(J, "draw", WF.shared),
    ):
        yield gaps


def verify():
    net, cfg, _ = W.network(2)
    reader = W.rgb()
    data = W.collect(net, 10, 0, "poor", 177)
    times = [97, 158, 176]
    start = time.monotonic()
    with active(True) as gaps:
        prod = W.evaluate(net, cfg, reader, data, "time", times, True)
    print("max error", np.array(gaps).max(0), flush=True)
    with active():
        quick = W.evaluate(net, cfg, reader, data, "time", times, True)
    assert np.array_equal(prod["scores"], quick["scores"])
    ref = W.evaluate(net, cfg, reader, data, "time", times, True)
    err = abs(quick["scores"] - ref["scores"])
    note = abs(quick["notes"].astype(np.float32) - ref["notes"].astype(np.float32))
    details = dict(
        original=ref["dt"],
        quick=quick["dt"],
        max_cell=float(np.max(err)),
        avg_cell=float(np.mean(err)),
        files=float(np.linalg.norm(note) / np.maximum(1, np.linalg.norm(ref["notes"].astype(np.float32)))),
        outputs=len(gaps),
        max_individual=np.array(gaps).max(0).tolist()[1:],
    )
    print(details, flush=True)
    assert details["max_cell"] < 0.0001 and details["avg_cell"] < 0.00001
    (HOME / "segments.json").write_text(json.dumps(details, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        net, cfg, _ = W.network(2)
        reader = W.rgb()
        with active():
            data = W.collect(net, 10, 0, "poor", 1001)
            W.evaluate(net, cfg, reader, data, "time", np.linspace(107, 1000, 8).astype(int))
