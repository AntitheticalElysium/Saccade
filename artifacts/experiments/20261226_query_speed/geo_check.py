"""Additional camera check after matching the CUDA reduction order on the fixture.
All steps on 24 independent train trajectories. A row or source change disqualifies the shortcut.
"""

import json, os
from base import M, D, torch, DIR
from gpu_checks import camera, interval
from projection import fast
import check_local as t
import numpy as np


@torch.no_grad()
def main():
    assert os.getenv("QS_ORDER", "1") == "1"
    torch.cuda.set_per_process_memory_fraction(0.83)
    t.dev = torch.device("cuda")
    model, mo, f, cfg, ck = t.load()
    layer = model.denoiser.place
    del ck
    test = fast(M.PlaceStore.candidates)
    results = []
    # Different input shards from the timing/calibration fixture.
    for start in range(0, 24, 2):
        pick = [(17 + 4 * i, (3 * i + 5) % 24) for i in range(start, start + 2)]
        facts = torch.stack([D.shard("artifacts/maze_v2", i)[j]["geometry"] for i, j in pick]).cuda()
        for a in range(0, 1001, 64):
            z = np.arange(a, min(1001, a + 64))
            st, args = camera(layer, facts, z, forever=True)
            src, where, spans, terms = st.candidates(*args)
            new = test(st, *args)
            good = [torch.equal(v, w) for v, w in zip((src, where, spans), new)]
            err = new[-1] - terms if all(good) and len(src) else None
            q = dict(
                map=pick,
                a=int(a),
                frames=len(z) * 2,
                points=len(src),
                exact=good,
                shifted=int((spans[:, 1] != new[2][:, 1]).sum()),
                size=int(len(new[0])),
                worst=float(err.abs().max()) if err is not None else None,
                rel=float(err.norm() / terms.norm()) if err is not None else None,
            )
            if start == 0 and a in [0, 320, 896]:
                q.update(
                    reference=interval(lambda st=st: st.candidates(*args), 8), fast=interval(lambda st=st: test(st, *args), 8)
                )
            results.append(q)
            del src, where, spans, terms, new, st, err
        print(pick, sum(z["points"] for z in results), sum(not all(z["exact"]) for z in results), flush=True)
        (DIR / "other_camera.json").write_text(json.dumps(results, indent=1, allow_nan=False) + "\n")
    assert all(all(e["exact"]) for e in results)


if __name__ == "__main__":
    main()
