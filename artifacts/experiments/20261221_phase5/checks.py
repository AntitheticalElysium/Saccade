"""Independent lineage audit before release. No model calls, selection or edits to source tapes."""

import hashlib, sys, json, torch, numpy as np
from pathlib import Path
from collections import Counter

R = Path(__file__).resolve().parent
C = R / "run"
data = C / "data"


def read(k):
    return json.loads((R / k).read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(p):
    return torch.load(p, map_location="cpu", weights_only=False, mmap=True)


def inputs():
    manifest = read("manifest.json")
    older = read("../20261221_shared_memory/balanced_manifest.json")
    train = set()
    original = set()
    for name in ["20261218_request_context", "20261220_law_demand"]:
        for path in (Path.home() / ".cache" / "saccade_runs" / name / "data").glob("batch*.json"):
            original.update(json.loads(path.read_text())["hashes"])
    train_conditions = Counter()
    for g in range(28, 37):
        b = manifest[str(g)]
        assert older["train"][str(g)] == b["rules"]
        train.update(b["hashes"])
        for a in b["rules"]:
            train_conditions[str((bool(set(a) - {"zombie_damage"}), a.get("zombie_damage", 2) != 2))] += 1
    assert len(train) == 216 and train <= original
    ref = manifest["0"]
    test = set(ref["hashes"])
    assert not test & original and len(test) == 24
    assert not test & set(older["test"][0]["hashes"])
    for i in range(4):
        assert manifest[str(i)]["hashes"] == ref["hashes"] and manifest[str(i)]["eps"] == ref["eps"]
    for k in range(24):
        a, b, c, d = [manifest[str(i)]["rules"][k] for i in range(4)]
        assert (
            not a
            and "zombie_damage" not in b
            and set(c) == {"zombie_damage"}
            and c["zombie_damage"] != 2
            and d == {**b, **c}
        )
    for g in (*range(4), *range(28, 37)):
        b = manifest[str(g)]
        with np.load(data / f"meta{g}.npz") as f:
            assert (f["valid"] & ~f["first"]).sum() == b["steps"]
            assert np.array_equal(f["first"][:, 1:], f["done"][:, :-1] & f["valid"][:, 1:])
            assert not f["delta"][f["first"]].any()
            assert not f["position"][f["first"]].any()
            pix = np.load(data / f"rgb{g}.npy", mmap_mode="r")
            fix = np.load(data / f"{g}_fix.npy", mmap_mode="r")
            crops = np.load(data / f"{g}_crop.npy", mmap_mode="r")
            for j, n in enumerate(b["lengths"]):
                for t in [0, n - 1, min(512, n - 1)]:
                    x, y = 7 * (fix[j, t].astype(int) - 1)
                    assert np.array_equal(pix[j, t, x : x + 21, y : y + 21], crops[j, t])
    return dict(
        train=len(train),
        train_conditions=train_conditions,
        unseen=len(test),
        crossed=4 * len(test),
        recorded_crops=13 * 24 * 3,
    )


def study(name):
    base = C / name
    recs = [json.loads(row) for row in (base / "trace.jsonl").read_text().splitlines()]
    layers = ("belief.mixers.0", "belief.mixers.4", "denoiser.blocks.2")
    counts = Counter()
    ids = []
    for step, item in enumerate(recs):
        assert item["update"] == step + 1
        assert item["L"] == (64 if step < 332 else 256)
        for w in item["ids"]:
            assert counts[w] == item["t"]
            counts[w] += item["L"]
            if not item["t"]:
                ids.append(w)
    assert len(recs) == 411 and set(counts) == set(range(672, 888)) and set(counts.values()) == {768}
    records = []
    for tag, cut in [("switch", 332), ("final", 411)]:
        path = base / f"{tag}.pt"
        snap = get(path)
        assert snap["k"] == cut and snap["arm"] == name
        assert all(snap["m"][k].isfinite().all() for k in snap["m"] if snap["m"][k].is_floating_point())
        s = snap["states"]
        restored = 0
        roles = []
        for st in s:
            assert ("cat" in st["rows"]) == (name == "scaffold")
            assert set(
                [
                    "g",
                    "p",
                    "v",
                    "fix",
                    "life",
                    "first",
                    "time",
                    "pos",
                    "phase",
                    "motion",
                    "action",
                    "value",
                    "key",
                    "terminal",
                    "percept",
                    "after_command",
                    "visual_key",
                    "sensory",
                ]
            ) <= set(st["rows"])
            t = st["t"]
            assert t == (512 if cut == 332 else 768)
            for i, w in enumerate(st["ids"]):
                g, j = divmod(w, 24)
                roles.append(w)
                with np.load(data / f"meta{g}.npz") as f:
                    for k, target in [
                        ("life", "life"),
                        ("first", "first"),
                        ("terminal", "done"),
                        ("motion", "delta"),
                        ("pos", "position"),
                        ("action", "act"),
                    ]:
                        np.testing.assert_array_equal(st["rows"][k][i].numpy(), f[target][j, :t])
                for field in ["p", "g", "v", "fix"]:
                    src = np.load(data / f"{g}_{field}.npy", mmap_mode="r")
                    np.testing.assert_array_equal(st["rows"][field][i].numpy(), src[j, :t])
                np.testing.assert_array_equal(st["rows"]["time"][i].numpy(), np.arange(t))
                restored += int(st["rows"]["terminal"][i].sum())
        assert list(roles) == recs[cut - 1]["ids"]
        if cut == 332:
            assert restored > 0
        records.append(dict(sha256=sha(path), stored_deaths=restored, age=snap["m"]["assoc.age"].item()))
    grads = {}
    for k in recs[0]["branches"]:
        x = [row["branches"][k] for row in recs if k in row["branches"]]
        grads[k] = dict(
            samples=len(x), positive=int(np.sum(np.array(x) > 0)), maximum=max(x), median=float(np.median(x))
        )
    for k in layers:
        assert grads[k]["positive"] > 0
    if name != "space":
        assert all(grads["assoc." + k]["positive"] > 0 for k in ["value", "query", "key"])
    if name != "belief":
        assert all(grads["visual." + k]["positive"] > 0 for k in ["output", "query", "key"])
    return dict(records=records, gradient=grads, ids=ids)


def main():
    rep = dict(enrollment=inputs())
    for arm in ["joint", "space", "belief", "soft", "scaffold"]:
        if not (C / arm / "final.pt").exists():
            continue
        rep[arm] = study(arm)
        assert rep["joint"]["ids"] == rep[arm]["ids"]
        print(arm, rep[arm]["records"])
    if "scaffold" in rep:
        (R / "verified.json").write_text(json.dumps(rep, indent=1) + "\n")


if __name__ == "__main__":
    main()
