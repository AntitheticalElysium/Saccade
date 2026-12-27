"""The change in log score after an intervention on one actor, paired by world."""

from pathlib import Path
import sys, json
import numpy as np
from decisions import estimate, ARMS

H = Path(__file__).resolve().parent


def monitor(tags, n, m):
    parent = []
    all_rows = []
    for tag in tags:
        files = sorted((H / "run" / tag / f"handoff_{n}_{m}").glob("*.npz"))
        assert len(files) == m
        keys = set()
        sample = {}
        for f in files:
            with np.load(f) as z:
                keys.add(str(z["parent"]))
                key = str(int(z["id"]))
                assert int(f.stem) == int(key)
                sample[key] = {k: z[k] for k in z.files}
        assert len(keys) == 1 and len(sample) == m
        parent.append(keys.pop())
        all_rows.append(sample)
    ids = list(all_rows[0])
    assert all(list(x) == ids for x in all_rows)
    labels = list(all_rows[0][ids[0]]["labels"])
    match = 0
    columns = {}
    for tag, table in zip(tags, all_rows):
        for i in ids:
            assert list(table[i]["labels"]) == labels
            ref = all_rows[0][i]
            for k in ["keep", "t", "need", "action", "prob"]:
                np.testing.assert_array_equal(table[i][k], ref[k])
            match = max(match, float(table[i]["gap"]))
        values = np.concatenate([table[i]["values"] for i in ids]).astype(float)
        ids_arr = np.concatenate([np.full(len(table[i]["keep"]), int(i)) for i in ids])
        selected = np.concatenate([table[i]["keep"] for i in ids])
        need = np.concatenate([table[i]["need"] for i in ids])
        act = np.concatenate([table[i]["action"] for i in ids])
        p = np.concatenate([table[i]["prob"] for i in ids])
        pred = values.argmax(-1)
        v = values - values.max(-1, keepdims=True)
        loss = np.log(np.exp(v).sum(-1, keepdims=True)) - v
        true = np.take_along_axis(loss, act[:, None, None], axis=-1)[..., 0]
        kl = (p[:, None] * loss).sum(-1)

        def stats(x, y):
            return np.stack(
                [
                    true[:, x] - true[:, y],
                    kl[:, x] - kl[:, y],
                    (pred[:, y] == act).astype(float) - (pred[:, x] == act),
                    pred[:, y] != pred[:, x],
                ],
                0,
            )

        for ix, name in enumerate(labels):
            key, case = name.split("-")
            if case in ("native", "early"):
                continue
            baseline = "dense" if case in ("best", "shared") else "native"
            columns.setdefault(name, []).append(stats(ix, labels.index(key + "-" + baseline)))
    assert all(key + "-open" in columns for key in ARMS)
    summary = dict(tags=tags, parents=parent, worlds=m, origins=ids, max_gap=match, groups={})
    for g, use in dict(all=selected, older=selected & (need == 0), recent=selected & (need == 1)).items():
        ix = ids_arr[use]
        if len(ix) < 25 or len(np.unique(ix)) < 8:
            continue
        out = summary["groups"][g] = dict(observations=int(len(ix)), games=int(len(np.unique(ix))), change={})
        for name, series in columns.items():
            vals = np.mean(series, axis=0)
            r = dict(
                zip(
                    ("loss_increase", "expected_increase", "accuracy_cost", "command_changed"),
                    estimate(vals[:, use], ix),
                )
            )
            out["change"][name] = r
            if g == "all":
                print(name, np.round(r["loss_increase"], 5), round(r["command_changed"][0], 4))
    title = tags[0] if len(tags) == 1 else "pooled"
    (H / f"{title}_routes_{m}.json").write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    monitor(sys.argv[1].split(","), *map(int, sys.argv[2:]))
