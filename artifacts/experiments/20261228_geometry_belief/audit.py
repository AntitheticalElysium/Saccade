"""Independent final checks. Read recorded files only. No PyTorch, simulator or model calls."""

from pathlib import Path
import json, sys, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
RUN = ROOT / "run"
DEV = Path.home() / ".cache" / "saccade_runs" / "20261223_maze_judge" / "panel" / "dev.npz"


def digest(path):
    with path.open("rb") as z:
        return hashlib.file_digest(z, "sha256").hexdigest()


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def save(name, obj, check):
    print(name, str(obj)[:440], flush=True)
    if not check:
        (ROOT / f"audit_{name}.json").write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def state(k):
    directory = RUN / f"matrix{k}"
    info = json.loads((directory / "source.json").read_text())
    assert digest(REPO / info["checkpoint"]) == info["model"]
    assert info["frames"] == k * 2560000 and info["layers"] == [3, 4, 5]
    for f, ref in info["sources"].items():
        assert digest(REPO / f) == ref
    assert digest(ROOT.parent / "20261228_aw16_motor" / "processor.py") == info["cpu"]
    assert digest(ROOT.parent / "20261223_writer_review" / "cpu.py") == info["formula"]
    with np.load(directory / "paired.npz") as pairs:
        twin = pairs["twins"]
        dev = pairs["dev"]
        assert np.all(np.isin(dev[:, 0] // 24, [2, 3, 4, 5]))
        assert np.all((dev[:, 1] >= pairs["ranges"][2]) & (dev[:, 1] < pairs["ranges"][3]))
        assert np.all(twin[:, 3] >= pairs["ranges"][3])
        ids = twin[twin[:, 4] > 0]
        assert len(dev) == 5979 and len(twin) == 1361 and len(ids) == 404
        assert len(np.unique(ids[:, 0])) == 24
        data = read(f"full_state{k}")
        count = {}
        for key in ("out", "mat"):
            margin = np.load(directory / f"prediction_{key}.npz")["score"]
            first, last = margin[:, ids[:, 1], ids[:, 2]], margin[:, ids[:, 3], ids[:, 2]]
            both_correct = (first > 0) & (last < 0)
            both_wrong = (first < 0) & (last > 0)
            percent = 0.5 + np.mean(np.sign(first) - np.sign(last)) / 4
            value = data[key]["never_asked"]
            assert abs(percent - value["balanced"][0]) < 1.0e-7
            assert abs(both_correct.mean() - value["both"][0]) < 1.0e-7
            count[key] = dict(
                both_correct=int(both_correct.sum()),
                both_wrong=int(both_wrong.sum()),
                same_sign=int((np.sign(first) == np.sign(last)).sum()),
                total=int(first.size),
                balanced=float(percent),
            )
    return dict(
        checkpoint=info["model"], frames=info["frames"], production_sources=len(info["sources"]), scores=count
    )


def route():
    result = {}
    episodes = set()
    num = 0
    for i in range(24):
        with np.load(RUN / "long" / f"{i}.npz") as a, np.load(RUN / "long" / f"grades-{i}.npz") as b:
            assert "llvmpipe" in str(a["renderer"]).lower()
            episodes.add(int(a["model_seed"]))
            assert a["actions"].shape == (4000,) and a["cam"].shape == (4001, 3)
            assert np.all(a["rows"][:, 2] - a["rows"][:, 0] >= 65)
            assert np.all(a["rows"][:, 2] % 32 == 1)
            for label, q in zip(("s", "t", "cell"), (0, 2, 3)):
                assert np.array_equal(a["rows"][:, q], b[label])
            num += len(b["physical"])
            result[i] = dict(
                n=len(a["rows"]),
                visible_hits=int(b["physical"].sum()),
                depth=a["quality"].tolist(),
                seed=int(a["model_seed"]),
            )
    assert len(episodes) == 24
    assert num == read("long")["results"]["poor"]["all"]["n"]
    return dict(paths=24, n=num, details=result)


def image(name):
    with np.load(RUN / "world" / name) as a:
        return dict(a)


ARMS = "poor-bare poor-time poor-shared clean-bare clean-time poor-guarded clean-guarded poor-tiny poor-off clean-off".split()
METRICS = ("code", "code_zero", "rgb", "rgb_zero")


def panel(groups):
    with np.load(DEV) as x:
        mazes = x["mazes"]
        all_ = {k: x[k] for k in ("cell_t", "cell_label", "cell_maze", "cell_last", "cell_cell")}
    holder = []
    files = set()
    for row, (g, j) in enumerate(mazes):
        if (int(g), int(j)) not in groups:
            continue
        choose = all_["cell_maze"] == row
        order = all_["cell_cell"][choose].reshape(-1, 81)
        assert np.all(order == np.arange(81))
        t = all_["cell_t"][choose].reshape(-1, 81)
        assert (t == t[:, :1]).all()
        kinds = all_["cell_label"][choose].reshape(-1, 81)
        select = sorted(sorted(range(len(kinds)), key=lambda k: -int((kinds[k] == 4).sum()))[:8])
        # The judge tracks nine rays per patch and the last time at least five were visible.
        last = all_["cell_last"][choose].reshape(-1, 81)[select]
        target = kinds[select]
        assert (last[target == 4] >= 65).all()
        values = []
        for label in ARMS:
            file = (
                f"frame-{g}-{j}-{label}.npz"
                if not label.endswith("off")
                else f"off-{g}-{j}-{label.split('-')[0]}.npz"
            )
            assert file not in files
            files.add(file)
            rec = image(file)
            assert np.array_equal(rec["kind"], target) and np.array_equal(rec["t"], t[select, 0])
            if "source" in rec:
                sha = json.loads(str(rec["source"]))
                for n in sha:
                    if n.endswith((".py", ".json", ".cpp")):
                        assert digest(ROOT / n) == sha[n]
                assert sha["model"] == json.loads((RUN / "matrix2" / "source.json").read_text())["model"]
            v = rec["scores"].astype("float64")
            assert v.shape == (8, 81, 5) and (v >= 0).all() and np.isfinite(v).all()
            values.append(v)
        mask = target == 4
        holder.append((int(g), int(j), int(mask.sum()), np.array([v[mask].sum(0) for v in values])))
    assert len(files) == len(groups) * len(ARMS)
    return holder


def full(screen):
    allset = [(a, b) for a in range(2, 6) for b in range(24)]
    early = {(g, j) for g, j in allset if j in (0, 3, 7, 12, 16, 21)}
    groups = early if screen else set(allset)
    table = panel(groups)
    index = json.loads((RUN / "world" / "summary_10_24.json").read_text()) if screen else read("all_worlds")
    outputs = {}
    for name, requested in [("all", groups), ("first", early), ("remaining", groups - early)]:
        if not requested:
            continue
        a = [v for g, j, n, v in table if (g, j) in requested]
        total = sum(n for g, j, n, v in table if (g, j) in requested)
        assert len(a) == len(requested)
        values = np.stack(a)
        summary = outputs[name] = dict(episodes=len(a), cells=total)
        reference = index["scores"]["all"]["return"]

        def compare(y, d):
            keep = d > 0
            y, d = y[keep], d[keep]
            q = float(y.sum() / d.sum() - 1)
            avg = float(y.mean() / d.mean() - 1)
            assert abs(q - avg) < 1.0e-9
            ratios = (y.sum() - y) / (d.sum() - d) - 1
            per = y / d - 1.0
            return dict(
                rate=q,
                lo=float(ratios.min()),
                hi=float(ratios.max()),
                wins=int((per < 0).sum()),
                median=float(np.median(per)),
            )

        for i, measure in enumerate(METRICS):
            a = summary[measure] = {}
            for field, j, k in [
                ("time", 1, 0),
                ("calibrated", 5, 0),
                ("time_vs_common", 1, 2),
                ("separate_vs_inside", 7, 5),
                ("calibrated_vs_decline", 5, 8),
                ("calibrated_clean", 6, 3),
                ("decline_clean", 9, 3),
            ]:
                a[field] = compare(values[:, j, i], values[:, k, i])
                if name == "all":
                    ref = reference[measure][field]
                    assert abs(ref["rate"][0] - a[field]["rate"]) < 1.0e-9
                    assert ref["benefit_count"] == a[field]["wins"]
                    assert total == reference[measure]["n"]
    return outputs


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k in ("2", "5"):
            save("state" + k, state(int(k)), False)
        elif k == "long":
            save(k, route(), False)
        elif k in ("screen", "full"):
            save("full", full(k == "screen"), k == "screen")
        else:
            raise ValueError(k)
