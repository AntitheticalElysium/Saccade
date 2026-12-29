"""Check four publications, causality, real gradients, restarts and changed prior state in one combined run."""

import copy
import gc
import json
from pathlib import Path
import sys
import torch
import numpy as np
import exercise_time as A
from runtime import TR, check

HERE = Path(__file__).parent.resolve()


def run(label, stress=False):
    check()
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.867)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(711)
    m, cfg, opt, st, s = A.build("cuda", 2, cap=810)
    notes = {}

    def report():
        (HERE / (label + ".json")).write_text(json.dumps(notes, indent=1, allow_nan=False) + "\n")

    with A.context("cuda"):
        for i in range(2):
            q = s.next(64)
            r, x = A.step(m, cfg, opt, st, q, i, chronology=True, take=True)
            notes[f"warm{i}"] = r
            assert r["reads"] == 3 and len(r["revisions"]) == 1
            print(i, r["revisions"], r["known"], flush=True)
            report()
            del x
        raw = s.next(256)
        probe = copy.deepcopy(m.state_dict())

        def observe(raw):
            m.load_state_dict(probe)
            with torch.no_grad():
                r, q = A.step(
                    m, cfg, opt, copy.deepcopy(st), raw, 4, chronology=True, update=False, take=True
                )
            assert len(r["revisions"]) == 4
            return r, q

        r, base = observe(raw)
        notes["observed"] = r
        for j in (63, 64, 177, 232):
            change = copy.deepcopy(raw)
            change["frames"][:, 8 + j :, :, :, :3] = 255 - change["frames"][:, 8 + j :, :, :, :3]
            _, other = observe(change)
            metrics = notes["alter" + str(j)] = {}
            for key in ("pre", "cov", "picture", "x", "variance"):
                t = j + int(key in ("pre", "cov"))
                earlier = A.gap(base[key][:, :t], other[key][:, :t])
                later = A.gap(base[key][:, t:], other[key][:, t:])
                metrics[key] = [earlier, later]
            print(j, metrics, flush=True)
            report()
            assert (
                max(x[0] for x in metrics.values()) < 0.00002 and min(x[1] for x in metrics.values()) > 1.0e-7
            )
        change = copy.deepcopy(raw)
        change["position"].fill(-312.0)
        change["frames"][..., 3] = 255 - change["frames"][..., 3]
        _, other = observe(change)
        notes["privileged"] = max(A.gap(base[k], other[k]) for k in base)
        assert notes["privileged"] == 0.0
        reset = copy.deepcopy(raw)
        j = 154
        where = 8 + j
        reset["world"][:, where:] += 231
        reset["episode"][:, where:] += 975
        reset["first"][:, where] = True
        reset["felt"][:, where, :3] = 0.0
        reset["prev_action"][:, where] = -1
        _, new = observe(reset)
        other = copy.deepcopy(reset)
        other["frames"][:, :where, :, :, :3] = 255 - other["frames"][:, :where, :, :, :3]
        _, changed = observe(other)
        notes["after_reset"] = {k: A.gap(v[:, j:], changed[k][:, j:]) for k, v in new.items() if k != "after"}
        report()
        for key in notes["after_reset"]:
            v = (new[key][:, j:] - changed[key][:, j:]).abs().flatten(2).amax((0, 2))
            bad = v.nonzero()
            if len(bad):
                print(
                    "first", key, int(bad[0]) + j, "new block maximum", float(v[: 192 - j].max()), flush=True
                )
        print("reset", notes["after_reset"], flush=True)
        assert max(notes["after_reset"].values()) < 2e-5
        del base, new, other, changed
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        r, _ = A.step(m, cfg, opt, st, raw, 4, chronology=True, take=True, bootstrap=True)
        notes["update"] = r
        notes["peak"] = torch.cuda.max_memory_allocated() / 2**30
        notes["committed"] = st["store"].t
        report()
        print("combined", r["loss"], r["g1"], r["revisions"], notes["peak"], flush=True)
        assert all(np.isfinite(v) and v > 0 for v in r["derivatives"].values()) and notes["committed"] == 392


if __name__ == "__main__":
    run(*sys.argv[1:])
