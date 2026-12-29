"""Expose the actual signed proposals of the spatial recurrence. No change to its inputs, carry or updates."""

import json
import gc
from unittest.mock import patch
from pathlib import Path
import sys, time
from base29 import TR, HERE, RUN, GPU, torch, np, sha, save
import core29 as C
import curve29 as Q
import evaluate29 as E
from sharing29 import check


@torch.no_grad()
def stream(model, head, arm, data):
    assert head.mode in ("active", "local")
    parts = []
    original = head.predict

    def keep(*args, **kwargs):
        y = original(*args, **kwargs)
        parts.append((y.z, y.gain))
        return y

    with patch.object(head, "predict", keep):
        history = Q.without_drawing(model, head, arm, data)
    z, a = [torch.cat(f, 1) for f in zip(*parts)]
    dates = C.B.clock(torch.arange(z.shape[1], device=C.DEV))
    difference = dates[data[1]["selected"].long()] - dates[None, :, None]
    weights = C.frame29.spectrum(head.power)
    after = C.B.explicit(history["field"][:, 0] / weights, difference * weights, z, a) * weights
    gap = float((after - history["estimate"]).abs().max())
    assert gap < 0.0001, gap
    assert torch.equal(history["estimate"][:, :-1], history["field"][:, 1:])
    return (
        dict(
            field=history["field"],
            proposal=z,
            strength=a,
            pose=data[1]["pose"],
            selected=data[1]["selected"],
        ),
        dates,
        weights,
        gap,
    )


def run(config, agent, panel):
    if GPU:
        TR.pin_kernels()
    domain, mode = panel.split("_")
    assert panel in ("dev_poor", "probe_poor", "dev_good")
    plan = json.loads((HERE / "separation_selection.json").read_text())["samples"][panel]
    model, head, arm, digest = E.opened(config, agent)
    study = Path(config).stem + "-" + agent
    folder = RUN / "revisions" / study / panel
    folder.mkdir(parents=True, exist_ok=True)
    cases = [(g + (134 if domain == "probe" else 0), j) for g, j in E.cases("dev")]
    tic = time.monotonic()
    for i in range(0, len(cases), 2):
        check()
        group = cases[i : i + 2]
        file = folder / f"{i}.npz"
        paths = [RUN / f"linked_inputs/{g}-{j}-{mode}.npz" for g, j in group]
        versions = {v.name: sha(v) for v in paths}
        assert all(plan["files"][k] == d for k, d in versions.items())
        sig = json.dumps(
            dict(
                model=digest,
                panel=panel,
                arm=agent,
                source=sha(__file__),
                calls=E.source(),
                curve=sha(HERE / "curve29.py"),
                items=versions,
            ),
            sort_keys=True,
        )
        if file.exists():
            with np.load(file) as d:
                assert str(d["sig"]) == sig and np.array_equal(d["rows"], group)
            continue
        data = C.block([(g, j, mode, 28439) for g, j in group])
        raw, clock, weight, exact = stream(model, head, arm, data)
        host = {k: v.cpu().numpy() for k, v in raw.items()}
        zero = 0
        if domain == "dev":
            for z, (g, j) in enumerate(group):
                with np.load(RUN / "evaluation-dev" / study / f"{mode}-{g}-{j}.npz") as ref:
                    assert json.loads(str(ref["header"]))["checkpoint"] == digest
                    zero = max(zero, float(np.max(np.abs(ref["field_full"] - host["field"][z]))))
                    assert np.array_equal(ref["pose"], host["pose"][z])
            assert zero < 1.0e-5, zero
        with file.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                rows=group,
                sig=sig,
                agreement=zero,
                exact=exact,
                clock=clock.cpu().numpy(),
                weight=weight.cpu().numpy(),
                **host,
            )
        file.with_suffix(".part").replace(file)
        if i % 16 == 0:
            print(agent, panel, i, zero, exact, round(time.monotonic() - tic, 2), flush=True)
        del raw, host, data


if __name__ == "__main__":
    for panel in sys.argv[3].split(","):
        run(sys.argv[1], sys.argv[2], panel)
