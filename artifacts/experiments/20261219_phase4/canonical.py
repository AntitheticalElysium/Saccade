"""Independent sensitivity. Follow the canonical AP1 7/8 context code at acquisition, write, pre-look and prediction."""

import sys, os, time, gc
import fresh
from saccade import model as M
import numpy as np
import torch

raw = fresh.RUN
fresh.RUN = raw / "canonical"
fresh.ROOT = fresh.ROOT / "canonical"
fresh.ROOT.mkdir(exist_ok=True)
fresh.RUN.mkdir(exist_ok=True)
for i in fresh.GROUPS:
    for k in (f"meta{i}.npz", f"rgb{i}.npy", f"batch{i}.json"):
        dest = fresh.RUN / k
        if not dest.exists():
            os.link(raw / k, dest)
        assert dest.samefile(raw / k)
code = M.shortcut_code


def canonical(signal, step, k_max):
    if isinstance(signal, int) and signal == 7 and step == 2 and k_max == 8:
        return code(signal, 3, k_max)
    return code(signal, step, k_max)


M.shortcut_code = canonical
assert M.shortcut_code(7, 2, 8) == 34 and M.shortcut_code(0, 2, 8) == 18 and M.shortcut_code(6, 2, 8) == 24
if __name__ == "__main__":
    for item in sys.argv[1:]:
        start = time.monotonic()
        sys.path.insert(0, str(fresh.ROOT.parent))
        print("starting", item, flush=True)
        if item == "acquire":
            fresh.encode()
        elif item == "sites":
            import sites

            sites.run()
            z = np.load(fresh.ROOT / "sites.npz")["sites"]
            old = np.load(raw.parent / "sites.npz")["sites"]
            for k in z.dtype.names:
                if k not in ("i", "b"):
                    assert np.array_equal(z[k], old[k]), k
            print("identical moments, number of different looks", int((z["i"] != old["i"]).sum()), flush=True)
        elif item == "coverage":
            import opportunities

            opportunities.run()
        elif item == "visits":
            import visit

            visit.run()
        elif item == "replay":
            import replay

            replay.main()
        elif item == "summary":
            import grade, leverage  # noqa: F401 - leverage computes the deletion check on import

            grade.paired()
        elif item == "cue":
            import before

            before.extract()
            before.test()
        elif item == "detail":
            import detail

            detail.run()
        elif item == "loop":
            import loop

            loop.main()
        elif item == "cache":
            import proxy

            proxy.run()
        else:
            raise ValueError(item)
        gc.collect()
        torch.cuda.empty_cache()
        print("complete", item, round(time.monotonic() - start, 2), flush=True)
