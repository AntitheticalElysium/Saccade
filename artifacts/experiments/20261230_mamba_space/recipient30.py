"""Would the same mature visual system use these different position estimates on the exact same memories?"""

from base30 import D, B, C, E, R, OLD, HERE, RUN, TR, torch, np, save, sha, check, GPU
from score29 import result
from pathlib import Path
import time, sys, json

ARMS = [
    "study-direct",
    "study-joint",
    "study-local",
    "restart-warm",
    "restart-reset",
    "restart-large",
    "development-young-120",
    "development-youngjoint-120",
    "development-young",
    "development-youngjoint",
]
NAMES = ["file", "off", "weight", *ARMS]


def path(name, m, g, j):
    return (D.RUN if name.startswith("study-") else RUN) / "evaluation-dev" / name / f"{m}-{g}-{j}.npz"


def extract(names, mode, group, sites, data):
    grades = {}
    for k in ["study-parent", *names]:
        rows = []
        for i, (g, j) in enumerate(group):
            with np.load(path(k, mode, g, j)) as f:
                assert np.array_equal(f["t"], sites[i].numpy())
                assert np.array_equal(f["pose"], data[1]["pose"][i].cpu().numpy())
                assert np.array_equal(f["eye"], data[0]["fixation"][i, C.P :].cpu().numpy())
                if k == "study-parent":
                    rows.append(f["screen"][[list(f["table"]).index(q) for q in ["file", "off"]]])
                else:
                    rows.append(f["field_full"])
        grades[k] = np.stack(rows)
    return grades


@torch.no_grad()
def call(mode, arms, tag):
    assert GPU
    TR.pin_kernels()
    names = ["file", "off", "weight", *arms]
    folder = RUN / f"receiver-{tag}"
    folder.mkdir(exist_ok=True)
    model, h, arm, ck = E.opened("study.json", "parent")
    seq = E.cases("dev")
    begin = time.monotonic()
    for i in range(0, 96, 2):
        check()
        group = seq[i : i + 2]
        refs = [sha(path(k, mode, g, j)) for k in ["study-parent", *arms] for g, j in group]
        sig = json.dumps(
            dict(model=ck, code=sha(__file__), eval=E.source(), source=refs, keys=names), sort_keys=True
        )
        dest = folder / f"{mode}-{i}.npz"
        if dest.exists():
            with np.load(dest) as a:
                assert str(a["signature"]) == sig
            continue
        data = C.block([(g, j, mode, 28439) for g, j in group])
        times, labels, _ = map(np.stack, zip(*[E.panel(g, j) for g, j in group]))
        slate = torch.as_tensor(times)
        x = extract(arms, mode, group, slate, data)
        seed = 22270 + group[0][0] * 24 + group[0][1]
        f = R.replay(model, h, arm, data, slate, mode="file", seed=seed)
        z = f[2]["noise"]
        assert torch.all(z == z[0, 0])
        opts = R.answers(h, arm, data, f, ["file", "off", "weight"])
        for k in arms:
            opts[k] = torch.from_numpy(x[k]).to(C.DEV), f[2]["prefix"]
        val = R.predict(model, arm, data, f, opts, repeat=4, seed=seed + 1, chunk=24)
        raw = torch.stack([val[k] for k in names], 1).cpu().numpy()
        gap = float(np.max(abs(raw[:, :2] - x["study-parent"])))
        assert gap < 0.00001, gap
        with dest.with_suffix(".part").open("wb") as target:
            np.savez(
                target, signature=sig, score=raw, labels=labels, pair=group, gap=gap, rate=float(z[0, 0])
            )
        dest.with_suffix(".part").replace(dest)
        if i % 12 == 0:
            print(mode, i, round(time.monotonic() - begin, 1), gap, flush=True)


def score(mode, arms, tag):
    folder = RUN / f"receiver-{tag}"
    items = []
    for i in range(0, 96, 2):
        with np.load(folder / f"{mode}-{i}.npz") as a:
            assert json.loads(str(a["signature"]))["code"] == sha(__file__)
            items.append(dict(a))
    val = np.concatenate([x["score"] for x in items]).astype(float)
    label = np.concatenate([x["labels"] for x in items])
    assert np.array_equal(np.concatenate([x["pair"] for x in items]), E.cases("dev"))
    names = ["file", "off", "weight", *arms]
    out = dict(identity=max(float(x["gap"]) for x in items), rate=float(items[0]["rate"]))
    for kind in ("return", "ordinary", "recent"):
        mask = (
            label == 4
            if kind == "return"
            else label == 2
            if kind == "recent"
            else np.ones_like(label, dtype=bool)
        )
        trial = val[:, :, 8:] if kind == "ordinary" else val[:, :, :8]
        total = (trial * mask[:, None]).sum((2, 3))
        cases = mask.sum((1, 2))
        table = {k: np.stack([cases, v], 1) for k, v in zip(names, total.T)}
        out[kind] = {k: result(v, table["weight"]) for k, v in table.items() if k != "weight"}
        if "development-young" in arms:
            for step in ("", "-120"):
                out[kind]["direct_vs_structured" + step] = result(
                    table["development-young" + step], table["development-youngjoint" + step]
                )
    assert out["return"]["file"]["cases"] == 6928
    save("common_" + tag + "_" + mode, out)
    print(mode, [(k, round(v["relative"][0] * 100, 2)) for k, v in out["return"].items()], flush=True)


if __name__ == "__main__":
    for m in ("poor", "good", "clean"):
        call(m, ARMS, "development")
        score(m, ARMS, "development")
