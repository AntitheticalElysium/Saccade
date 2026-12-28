"""Train the same signed local network on the date pairs the deployed search would propose.
Keep the camera change model frozen. No maps, class names or score targets enter the fit."""

import numpy as np, torch, json, sys, time
from pathlib import Path
from unittest.mock import patch
from collections import defaultdict
import walk_data as W, trust as T, confidence as L
import vector_information as V, transfer as X, resurvey as R
from walk_data import E, B, turn, ROOT, RUN
from trajectory_data import BASE, MOMENT
from hidden import l2

P = W.TIMES[::8]
FOLDER = BASE / "vectors"
FOLDER.mkdir(exist_ok=True)
NAMES = ("parent", "repeat", "visits")


def target(actual, position, choices, t):
    # Predictions point from the displaced relationship toward the more reliable one.
    def local(p):
        a = p[np.arange(len(p))[:, None, None], choices]
        now = p[:, t]
        return turn(-now[..., None, 2], a[..., :2] - now[:, :, None, :2])

    return (local(actual) - local(position)).astype("float32")


def samples(groups, source):
    x = []
    expected = []
    w = W.SIGNALS.index(source)
    for g in groups:
        experience = torch.load(BASE / f"train{g}.pt", weights_only=True, mmap=True, map_location="cpu")
        truth = E.sensor(g)["pose"]
        for i, condition in enumerate(W.CONDITIONS):
            p = W.perceived(truth, g, condition)
            which = experience["old"][:, i].numpy()
            assert np.all(which + 65 <= MOMENT[None, :, None])
            features = experience["feat"][:, i, w].reshape(-1, 2, 84)
            # Prior rollout inputs were rounded on disk. Use identical precision in the two new fits.
            x.append(features.half().float())
            delta = target(truth, p, which, MOMENT)
            if condition == "clean":
                assert abs(delta).max() < 0.0001
            expected.append(torch.from_numpy(-delta).view(-1, 2, 2))
    features = torch.cat(x)
    return dict(
        features=features, error=torch.cat(expected), kind=torch.zeros(len(features), dtype=torch.int64)
    )


def matching(source, n):
    src = E.load(E.FIT, "mixed", source)
    gen = torch.Generator().manual_seed(91)
    candidates = torch.cat(
        [torch.randperm(len(src["features"]), generator=gen) for _ in range(1 + n // len(src["features"]))]
    )[:n]
    return dict(features=src["features"][candidates].half().float(), error=src["error"][candidates].float())


def file(source, tag, seed):
    return E.files(source, seed) if tag == "parent" else FOLDER / f"{source}-{tag}-{seed}.pt"


def train():
    out = {}
    for source in ("estimated", "correct"):
        check = samples(E.EARLY, source)
        inputs = samples(E.FIT, source)
        again = matching(source, len(inputs["features"]))
        assert inputs["features"].shape == again["features"].shape == (77760, 2, 84)
        for seed in E.SEEDS:
            for tag, train in [("repeat", again), ("visits", inputs)]:
                dest = file(source, tag, seed)
                if not dest.exists():
                    ck = E.fit(train, check, seed)
                    torch.save({**ck, "digest": B.sha(Path(__file__))}, dest.with_suffix(".part"))
                    dest.with_suffix(".part").replace(dest)
                r = torch.load(dest, weights_only=True, map_location="cpu")
                assert r["digest"] == B.sha(Path(__file__))
                out[dest.stem] = r["early"]
                print(dest.stem, np.argmin(r["early"]) + 1, round(min(r["early"]), 5), flush=True)
    (ROOT / "vector_fit.json").write_text(json.dumps(out, indent=1) + "\n")


def predicted(data, tag, source):
    feat = data[source + "_fields"][:, ::8]
    assert feat.shape == (24, 109, 2, 84)
    if tag == "parent":
        return data[source][:, :, ::8]
    x = torch.as_tensor(feat).float()
    y = []
    for seed in E.SEEDS:
        model = torch.load(file(source, tag, seed), map_location="cpu", weights_only=True)
        assert model["digest"] == B.sha(Path(__file__))
        q = E.guess(dict(features=x), model).numpy()
        y.append(turn(data["pose"][:, P, None, 2], q))
    return np.stack(y)


def replace_vector(data, source, signal):
    arr = data[source].copy()
    arr[:, :, ::8] = signal
    return {**data, source: arr}


@torch.no_grad()
def read(tag):
    dev = tag == "dev"
    groups = E.DEV if dev else (140, 141, 130, 131)
    queries = W.old_queries() if dev else X.panel(groups)[0]
    models = {k: L.restore("time", k)[0] for k in E.SEEDS}
    settings = T.selected()
    result = {}
    tic = time.monotonic()
    for condition in W.CONDITIONS:
        rows = defaultdict(list)
        for g in groups:
            raw = E.sensor(g)
            data = T.CE.supplied(g, condition)
            truth = target(raw["pose"], data["pose"], data["s"][:, ::8], P)
            truth = turn(data["pose"][:, P, None, 2], truth)
            native, fade = T.CE.static(RUN / f"population{g}.npz")
            for name in (*NAMES, "other"):
                vec = predicted(data, "visits" if name == "other" else name, "estimated")
                if name == "other":
                    # Same size, time and movement regime. Substitute a different journey's
                    # proposed correction only. Preserve the current evidence for the gain network.
                    vec = np.roll(vec, 2, axis=1)
                changed = replace_vector(data, "estimated", vec)
                err = l2(vec - truth[None]).mean(0)
                amount = l2(truth)
                rows[name + "_residual"].append(err)
                if name == "parent":
                    rows["initial"].append(amount)
                    rows["groups"].append(np.arange(24) + 24 * g)
                outcomes = []
                for i, k in enumerate(E.SEEDS):
                    m = models[k]
                    p = T.CE.params(m, changed, "estimated", i, P)
                    h = T.CE.sequence(p, m.head.softmax(0).view(1, 4, 1, 1), (native[i], fade))
                    maze, before, state, v, predict, inp, mask = T.output_at(
                        m, p, h, queries, changed, raw, g, "estimated"
                    )
                    w = T.readout(inp, settings[str(k)])["selected"]
                    w[~mask] = 0.0
                    outcomes.append(predict(w[:, None] * v).astype(float))
                if name == "parent":
                    rows["maze"].append(maze)
                    rows["file"].append(before.astype(float))
                rows[name].append(np.stack(outcomes))
            print(tag, condition, g, round(time.monotonic() - tic, 1), flush=True)
        y = {k: np.concatenate(v, axis=-1 if k in (*NAMES, "other") else 0) for k, v in rows.items()}
        z = result[condition] = {}
        query = y["maze"]
        initial = y["initial"]
        stat = lambda delta: E.interval(delta, y["groups"])
        whole = lambda x: E.interval(x, query)
        z.update(input=stat(initial), file=whole(y["file"]), n=len(query))
        for name in (*NAMES, "other"):
            error = y[name + "_residual"]
            v = y[name].mean(0)
            info = z[name] = dict(
                residual=stat(error),
                placement=whole(v),
                gain=whole(v - y["file"]),
                vs_parent=whole(v - y["parent"].mean(0)),
                vs_repeat=whole(v - y["repeat"].mean(0)),
                fits=(y[name] - y["file"]).mean(1).tolist(),
            )
            for key, mask in [
                ("local", initial < 0.5),
                ("medium", (initial >= 0.5) & (initial < 1.5)),
                ("distant", initial >= 1.5),
            ]:
                if not mask.any():
                    continue
                info[key] = dict(
                    n=int(mask.sum()),
                    input=E.interval(initial, y["groups"], mask),
                    residual=E.interval(error, y["groups"], mask),
                )
            print(condition, name, round(info["residual"][0], 4), np.round(info["gain"], 4), flush=True)
        if dev:
            prev = json.loads((ROOT / "trust_dev.json").read_text())[condition + "-estimated"]["selected"][
                "score"
            ][0]
            assert abs(prev - z["parent"]["placement"][0]) < 0.00001
    (ROOT / f"vector_{tag}.json").write_text(json.dumps(result, indent=1) + "\n")


@torch.no_grad()
def switches():
    load = T.CE.supplied
    facts = {}
    for label in ("repeat", "visits"):

        def new(g, kind):
            data = load(g, kind)
            for key in ("estimated", "correct"):
                data = replace_vector(data, key, predicted(data, label, key))
            return data

        with patch.object(T.CE, "supplied", new):
            data = [V.snapshots(g) for g in R.GROUPS]
        z = {k: np.concatenate([item[k] for item in data]) for k in data[0]}
        order = np.argsort(-z["q"])
        _, which = np.unique(np.c_[z["maze"], z["ids"]][order], axis=0, return_index=True)
        for title, idx in [("all", np.arange(len(order))), ("one", order[which])]:
            first = json.loads((ROOT / "vector_information.json").read_text())[title]
            summary = facts[label + "_" + title] = {}
            for metric in ("object", "camera"):
                base = z[metric + "_file"][idx]
                for key in ("visible", "aligned", "range", "perfect"):
                    k = metric + "_" + key
                    summary[k] = E.interval(base - z[k][idx], z["maze"][idx])
                    if key == "perfect":
                        assert abs(first[k]["gain"][0] - summary[k][0]) < 0.00001
            print(
                label,
                title,
                *[np.round(summary["object_" + k], 4) for k in ("visible", "aligned", "range")],
                flush=True,
            )
    (ROOT / "vector_switch.json").write_text(json.dumps(facts, indent=1) + "\n")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if task == "train":
            train()
        elif task == "switch":
            switches()
        else:
            assert task in ("dev", "extra")
            read(task)
