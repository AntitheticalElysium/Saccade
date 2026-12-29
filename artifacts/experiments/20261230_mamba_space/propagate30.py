"""Follow exactly the same physical comparison interventions through the replay."""

import json, time, sys
from pathlib import Path
from base30 import C, B, D, E, R, TR, HERE, RUN, OLD, sha, np, torch, GPU, save, check, replacement
import boundary29 as W
from score29 import boots, ci

HORIZONS = (0, 1, 4, 16, 64, 128, 256)


def align(h, fixed, idx, times, key, axes, phi):
    w = times[:, None] + torch.tensor(HORIZONS, device=C.DEV)[None, :]
    valid = w < 1000
    w = w.clamp_max(999)

    def point(field):
        d = (field[idx[:, None], w + 1] @ key[:, None, :, None]).squeeze(-1)
        return (axes[:, None] @ B.rot(d, -phi[:, None])[..., None]).squeeze(-1)

    return point(h["field"]), point(fixed), h["posterior"][idx[:, None], w].float(), valid


def pack(series):
    a, b, x, valid = (torch.stack(u, 1) for u in zip(*series))
    # response to a +25 versus a -25 cm displacement expressed in the original two axes
    gain = lambda z: (z[:, [2, 4]] - z[:, [1, 3]]) / 0.5
    step = gain(x).norm(dim=-1) * 0.5 / x[:, 0, None].norm(dim=-1).clamp_min(1.0e-10)
    return {
        k: v.cpu().numpy()
        for k, v in dict(full=gain(a), held=gain(b), neural=step, ok=valid[:, 0]).items()
    }


measure = replacement(
    W.evaluate,
    [
        ("length = min(1001, 64 * ((int(times.max()) + 65) // 64))", "length = 1001"),
        ("responses = []", "series = []\n    responses = []"),
        (
            'rn = h["noise"][idx, times]',
            'series.append(align(h,fixed,idx,times,key,axes,phi))\n        rn = h["noise"][idx, times]',
        ),
        (
            "return torch.stack(responses, 1).cpu().numpy(), gap",
            "return torch.stack(responses, 1).cpu().numpy(), gap, pack(series)",
        ),
    ],
    align=align,
    pack=pack,
)


def process(config, key, mode):
    if GPU:
        TR.pin_kernels()
    sample = W.evidence(mode)
    if config == "study":
        loader = E.opened
        store = D.RUN
    else:
        from develop30 import model as loader

        store = RUN
    model, head, arm, sig = loader(config + ".json", key)
    tag = config + "-" + key
    folder = RUN / ("pulse-" + tag)
    folder.mkdir(exist_ok=True)
    cases = E.cases("dev")
    tic = time.monotonic()
    for i in range(0, 96, 2):
        check()
        file = folder / f"{mode}-{i}.npz"
        group = cases[i : i + 2]
        inp = [sample[k] for k in group]
        ref = [store / "evaluation-dev" / tag / f"{mode}-{g}-{j}.npz" for g, j in group]
        identity = dict(
            state=sig,
            program=sha(__file__),
            original=sha(OLD / "boundary29.py"),
            data=sha(OLD / "boundary_selection.json"),
            forecasts=[sha(f) for f in ref],
        )
        if file.exists():
            with np.load(file) as y:
                assert json.loads(str(y["sig"])) == identity
            continue
        previous, diff, out = measure(model, head, arm, inp, mode, ref)
        old = (previous[:, [2, 4], :4] - previous[:, [1, 3], :4]) / 0.5
        matched = np.abs(old - np.concatenate([out["full"][:, :, 0], out["held"][:, :, 0]], -1)).max()
        assert matched < 1.0e-5
        if i == 0:
            expected, _ = W.evaluate(model, head, arm, inp, mode, ref)
            assert np.max(np.abs(previous - expected)) < 1.0e-5
        with file.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                **out,
                sig=json.dumps(identity),
                max_error=max(diff, float(matched), float(previous[:, :, 5:].max())),
                ids=group,
            )
        file.with_suffix(".part").replace(file)
        if i % 12 == 0:
            print(tag, mode, i, round(time.monotonic() - tic, 1), flush=True)
    summarize(tag, mode, folder)


def summarize(tag, mode, folder):
    samples = []
    err = 0
    for i in range(0, 96, 2):
        with np.load(folder / f"{mode}-{i}.npz") as y:
            err = max(float(y["max_error"]), err)
            samples.append(dict(y))
    assert np.array_equal(E.cases("dev"), np.concatenate([q["ids"] for q in samples]))
    pooled = {
        k: np.concatenate([x[k] for x in samples], axis=0).astype(float)
        for k in ("full", "held", "neural", "ok")
    }
    valid = pooled["ok"].astype(bool)
    out = dict(check=err)
    for which in ("all", "fixed"):
        origin = out[which] = {}
        for j, t in enumerate(HORIZONS):
            ix = valid[:, j].copy()
            if which == "fixed":
                ix &= valid[:, HORIZONS.index(128)]

            def band(a):
                v = a[ix]
                return [v.mean(), *ci(boots(len(v)) @ v / len(v))]

            q = origin[t] = dict(count=int(ix.sum()))
            for typ in ("full", "held"):
                x = pooled[typ]
                a, b = x[:, 0, j, 0], x[:, 1, j, 1]
                q[typ] = dict(
                    normal=band(a),
                    along=band(b),
                    gap=band(a - b),
                    initial=band(x[:, 0, 0, 0]),
                    absolute=band(np.abs(a)),
                    change=band(a - x[:, 0, 0, 0]),
                )
            q["neural"] = dict(
                activation=band(pooled["neural"][:, 0, j]),
                through_hidden=band(pooled["full"][:, 0, j, 0] - pooled["held"][:, 0, j, 0]),
            )
    print(
        tag,
        mode,
        "time",
        [(k, round(z["full"]["normal"][0], 4)) for k, z in out["all"].items()],
        flush=True,
    )
    save("pulse_" + tag + "_" + mode, out)


if __name__ == "__main__":
    for mode in sys.argv[3].split(","):
        process(sys.argv[1], sys.argv[2], mode)
