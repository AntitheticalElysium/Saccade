"""Read only a prespecified head under the exact same controls and judge. TRAIN durations set the two heads."""

from base30 import torch, np, HERE, RUN, save, sha, GPU, check
import twodates30 as T
import linear30 as L
import json, sys, time, gc

INDEX = (21, 6)
LABELS = ("long", "runner")


def one(name, ref):
    # The reservoir has an independently drawn recurrence. Use the same two slots for a same-size control.
    f = HERE / (
        "duration_study-" + ("parent" if name == "reservoir" else name) + ".json"
    )
    book = json.loads(f.read_text())
    ids = tuple(
        np.argsort(np.array(book["poor"]["256"]["heads"]).reshape(-1))[-2:][::-1]
    )
    assert ids == INDEX
    tic = time.monotonic()
    whole, y, body, e, stamp = L.open_data(name, "carry")
    whole = whole.reshape(360, 3, L.N, 24, -1)
    small = [np.ascontiguousarray(whole[:, :, :, i]) for i in INDEX]
    assert small[0].shape[-1] == 4096
    del whole
    old = RUN / f"ridge_{name}.npz"
    with np.load(old) as v:
        assert np.array_equal(y[264:], v["target"])
        pred = {k: v[k] for k in ("current", "carry", "h")}
    changes = {"reported": [T.baseline(x) for x in ref]}
    older = RUN / f"twodates_{name}.npz"
    with np.load(older) as v:
        for k in pred:
            changes[k] = [T.errors(x, v[k + str(d)]) for x, d in zip(ref, T.DELAY)]
    details = {}
    heldout = {}
    for k, x in zip(LABELS, small):
        check()
        gram = L.kernel(x)
        pred[k], pen = L.regression(gram, y)
        del gram
        rec = details[k] = dict(original=pen)
        changes[k] = []
        for delta, pair in zip(T.DELAY, ref):
            a = delta // 64
            val, selection = T.regress(x[:, :, a : a + T.W], pair[1], "cuda")
            changes[k].append(T.errors(pair, val))
            heldout[k + str(delta)] = val
            rec[delta] = selection
        print(k, round(time.monotonic() - tic, 1), flush=True)
    pth = RUN / f"component_{name}.npz"
    np.savez_compressed(pth, **heldout, **{k: pred[k] for k in LABELS})
    m = L.evaluate(y, body, pred)
    t = T.score(changes)
    save(
        "component_" + name,
        dict(
            duration=sha(f),
            identity=stamp,
            sources=[sha(__file__), sha(old), sha(older)],
            direct=m,
            pairs=t,
            penalties=details,
            indices=INDEX,
            responses=sha(pth),
        ),
    )
    print(
        name, [(k, round(v["poor"]["average"][2], 4)) for k, v in m.items()], flush=True
    )


if __name__ == "__main__":
    assert GPU
    torch.backends.cuda.matmul.allow_tf32 = False
    labels = T.targets()
    for key in sys.argv[1:]:
        one(key, labels)
        gc.collect()
        torch.cuda.empty_cache()
