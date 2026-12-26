"""Conservative upper envelope of coexisting tensor bytes on disk."""

from base import torch, TR, HERE, M, D
from saccade.predictive_eye import TRACE
import json, shutil


def bytes_in(o):
    seen = set()

    def visit(z):
        if torch.is_tensor(z):
            t = z.untyped_storage()
            if t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                return t.nbytes()
        elif isinstance(z, dict):
            return sum(visit(q) for q in z.values())
        elif isinstance(z, (list, tuple)):
            return sum(visit(q) for q in z)
        elif hasattr(z, "__dict__"):
            return visit(vars(z))
        return 0

    return visit(o)


def main():
    old = torch.load(
        HERE.parents[1] / "saccade_asking_craftax/p1_world1/ckpt_02.pt", weights_only=False, mmap=True, map_location="cpu"
    )
    cfg = TR.load_cfg()
    m = M.M0(cfg)
    TR.set_location(m, cfg)
    eps = D.load_split(cfg)["train"]
    limit = max(sum(eps[i].T + 1 for i in grp) for grp in D.worlds(eps)) + 8 + 256
    st = m.denoiser.place.store(16, limit, "cpu")
    sensor = bytes_in([*(getattr(st, k) for k in st.ROWS), st.value])
    weights = bytes_in(m.state_dict())
    state = sum(bytes_in(old[k]) for k in ("streams", "record", "carry", "cache", "fixation_controller", "rng"))
    eye = old["fixation_controller"]
    min_eye = bytes_in({k: v for k, v in eye.items() if k not in ("anchor", "buffer", "optimizer")})
    full = 3 * weights + sensor + state + 24 * 2**20
    slim = weights + min_eye + 2 * 2**20
    trace = TRACE.itemsize * 25600000
    peak = full * 2 + slim * 10 + trace + 24 * 2**20
    d = dict(
        rows=limit,
        model=weights,
        ledger=sensor,
        other=state,
        full=full,
        slim=slim,
        trace=trace,
        peak_bytes=peak,
        free=shutil.disk_usage(HERE).free,
    )
    print(d, flush=True)
    (HERE / "storage.json").write_text(json.dumps(d, indent=1) + "\n")


if __name__ == "__main__":
    main()
