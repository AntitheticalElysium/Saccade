"""Read-only crossed interventions. Validate against the three predictions kept in the original comparison."""

from pathlib import Path
import sys, json, time, gc
from base29 import torch, np, TR, GPU, RUN, HERE, sha, save, replacement
import core29 as C
import evaluate29 as E
import read29 as R
import score29 as S
from sharing29 import check

LABELS = [
    "full",
    "deny",
    "now",
    "pos_deny",
    "var_deny",
    "pos_now",
    "var_now",
    "earlier",
    "pos_earlier",
    "var_earlier",
]

# The linked estimate comes as already-evaluated displacements for these questions.
# Its scalar prefix is in units of 0.001 m². Keep all four original forward paths.
predict = replacement(
    R.predict,
    [
        ('if name == "earlier":', 'if name in ("earlier", "pos_earlier"):'),
        (
            'if name in ("off", "weight", "file"):',
            """if name == "pos_earlier":
                        v = F.pad((trace[lane, t-1, None]-trace[lane]).clamp_min(0)+1.e-4,(P,0),value=1.0).contiguous()
                    if name == "var_earlier":
                        v = F.pad(.001*(trace[lane, t-1, None]-trace[lane]).float().clamp_min(0)+1.e-4,(P,0),value=1.0).contiguous()
                    if name in ("off", "weight", "file"):""",
        ),
    ],
)


def load_prior(group, mode, measurement, times):
    lines = []
    source = json.loads((HERE / "prior_check.json").read_text())["source"]
    for i, (g, j) in enumerate(group):
        with np.load(RUN / "prior" / f"{g}-{j}-{mode}.npz") as f:
            assert json.loads(str(f["source"])) == source
            assert np.array_equal(f["pose"], measurement[1]["pose"][i].cpu().numpy())
            assert np.array_equal(f["times"], times[i].numpy())
            lines.append((f["d"], f["path"]))
    return tuple(torch.as_tensor(np.stack(a), device=C.DEV) for a in zip(*lines))


@torch.no_grad()
def run(config, agent, mode):
    if GPU:
        TR.pin_kernels()
    model, head, arm, digest = E.opened(config, agent)
    doc = json.loads((HERE / config).read_text())
    root = RUN / "evaluation-dev" / (doc["label"] + "-" + agent)
    trial = RUN / ("combine-" + doc["label"] + "-" + agent)
    trial.mkdir(exist_ok=True)
    line = E.cases("dev")
    allow = doc["evaluation"]
    b = allow["batch"]
    reps = allow["draws"]
    assert b == 2
    tic = time.monotonic()
    for k in range(0, len(line), b):
        check()
        group = line[k : k + b]
        files = [root / f"{mode}-{g}-{j}.npz" for g, j in group]
        dst = trial / f"{mode}-{k}.npz"
        sig = dict(ck=digest, files=[sha(f) for f in files], code=sha(__file__), evaluator=E.source())
        if dst.exists():
            with np.load(dst) as v:
                assert sig == json.loads(str(v["header"]))
            continue
        measurement = C.block([(g, j, mode, 28439) for g, j in group])
        times = torch.as_tensor(np.stack([E.panel(g, j)[0] for g, j in group]))
        extras = [m for m in allow["modes"].get(agent, allow["modes"]["main"]) if m in E.SIDE]
        seed = 22270 + group[0][0] * 24 + group[0][1]
        history = R.replay(model, head, arm, measurement, times, seed=seed, interventions=extras)
        options = R.answers(head, arm, measurement, history, LABELS[:3])
        options["earlier"] = load_prior(group, mode, measurement, times)
        for other in ("deny", "now", "earlier"):
            options["pos_" + other] = options[other][0], options["full"][1]
            options["var_" + other] = options["full"][0], options[other][1]
        values = predict(model, arm, measurement, history, options, repeat=reps, seed=seed + 1, chunk=24)
        u = torch.stack([values[q] for q in LABELS], 1).cpu().numpy()
        peak = 0.0
        labels = []
        for z, p in enumerate(files):
            with np.load(p) as sample:
                meta = json.loads(str(sample["header"]))
                assert meta["checkpoint"] == digest and meta["sources"] == E.source()
                assert np.array_equal(sample["t"], times[z].numpy())
                labels.append(sample["surface"])
                for key in [*LABELS[:3], "earlier"]:
                    i = LABELS.index(key)
                    gap = float(
                        np.max(np.abs(u[z, i] - sample["screen"][list(sample["table"]).index(key)]))
                    )
                    peak = max(peak, gap)
        assert peak < 1.0e-5, peak
        with dst.with_suffix(".part").open("wb") as f:
            np.savez(f, header=json.dumps(sig), gap=peak, walks=group, surface=labels, values=u)
        if k % 10 == 0:
            print(mode, k, peak, round(time.monotonic() - tic, 1), flush=True)
        dst.with_suffix(".part").replace(dst)
        del measurement, history, options, values
        gc.collect()


def summarize(config, who, mode):
    from score29 import boots, ci

    doc = json.loads((HERE / config).read_text())
    p = RUN / ("combine-" + doc["label"] + "-" + who)
    peak = 0
    values = []
    labels = []
    walks = []
    for n in range(0, 96, 2):
        with np.load(p / f"{mode}-{n}.npz") as f:
            peak = max(peak, float(f["gap"]))
            values.extend(f["values"])
            labels.extend(f["surface"])
            walks.extend(map(tuple, f["walks"]))
    assert walks == E.cases("dev")
    z = np.stack(values).astype(float)
    labels = np.stack(labels)
    out = {"identity": peak}
    bag = boots(len(z))
    for title in ("return", "recent", "ordinary", "all"):
        mask = np.ones_like(labels, dtype=bool)
        if title == "return":
            mask = labels == 4
        if title == "recent":
            mask = labels == 2
        s = (z[:, :, 8:] if title == "ordinary" else z[:, :, :8]) * mask[:, None]
        v = dict(zip(LABELS, s.sum((2, 3)).T))
        base = v["full"]
        summary = out[title] = dict(sites=int(mask.sum()))
        for alt in ("deny", "now", "earlier"):
            a, b, c = v["pos_" + alt], v["var_" + alt], v[alt]
            df = (a - base + c - b) / 2
            dv = (b - base + c - a) / 2
            assert np.allclose(df + dv, c - base)
            row = summary[alt] = {}
            for key, x in dict(
                position_alone=a - base,
                dispersion_alone=b - base,
                interaction=c - a - b + base,
                position=df,
                dispersion=dv,
                total=c - base,
            ).items():
                row[key] = [x.sum() / base.sum(), *ci((bag @ x) / (bag @ base))]
            print(
                title,
                alt,
                *[
                    key + " " + str(round(100 * row[key][0], 3))
                    for key in ("position", "dispersion", "total")
                ],
            )
    save(f"crossed_{doc['label']}_{who}_{mode}", out)


if __name__ == "__main__":
    for mode in sys.argv[3].split(","):
        run(sys.argv[1], sys.argv[2], mode)
        summarize(sys.argv[1], sys.argv[2], mode)
