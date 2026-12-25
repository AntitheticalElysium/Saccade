"""Matched curriculum intervention and fresh held-out controls in the frozen belief."""

from pathlib import Path
from importlib import import_module
import inspect, sys, zlib, json, shutil, tempfile, types
import numpy as np, torch
from fresh_grade import copy, STEPS
from balance import location
from fresh import workspace
import study as S
import prepare as Q
from prepare import R, cache, DEV, guard, setup, I
import assess

B = location()
seeds = (53782, 53783, 53784)
tags = ("percept", "percept+none", "percept+latent")


def original_data():
    return Path.home() / ".cache/saccade_runs/20261220_law_demand/data"


@torch.no_grad()
def encode():
    m = I.model("control", DEV)
    enc = import_module("artifacts.experiments.20261218_phase2.encode")
    base, ck = enc.init()
    eye = enc.EV.Evaluation(ck, B / "unused", True, DEV).rollout(base)
    src = inspect.getsource(enc.batch)
    discard = src[src.index("        # Store basis") : src.index("        for name, tensor")]
    report = json.load(open(R / "balanced_manifest.json"))
    for g in [0, 1, 2, 3, *range(28, 37)]:
        guard()
        file = B / f"subset{g}.npz"
        if file.exists():
            continue
        ids = np.arange(24) if g < 4 else np.asarray(report["lanes"][str(g)])
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="episode-projection-") as folder:
            w = Path(folder)
            shutil.copyfile(B / f"meta{g}.npz", w / f"meta{g}.npz")
            meta = dict(np.load(w / f"meta{g}.npz"))
            size = 2000 if g < 4 else 5000
            rgb = np.lib.format.open_memmap(w / f"rgb{g}.npy", "w+", np.uint8, (24, size + 250, 63, 63, 3))
            for i in ids:
                rgb[i] = np.frombuffer(
                    zlib.decompress((B / f"packed{g}" / f"{i}.bin").read_bytes()), np.uint8
                ).reshape(rgb.shape[1:])
            rgb.flush()
            del rgb
            edits = [(discard, "        save=dict(p=p.half(), g=sharp.half(), v=v.half(), fix=fix.byte())\n")]
            if g < 4:
                edits += [
                    ('int(meta["length"].max())', "int(meta['valid'].shape[1])"),
                    ("718311 + g", "919302"),
                ]
            else:
                # Reproduce the factual gaze random draws before the trajectory can diverge.
                oldlen = int(np.load(original_data() / f"meta{g}.npz")["length"].max())
                edits.append(
                    (
                        "uniform = torch.rand(b, L, dtype=torch.float64, device=DEV, generator=rng)",
                        f"""uniform = torch.rand(b, {oldlen}, dtype=torch.float64, device=DEV, generator=rng)
    if L > {oldlen}:
        uniform=torch.cat([uniform,torch.rand(b,L-{oldlen},dtype=torch.float64,device=DEV,generator=EV.generator(DEV,881819+g))],1)""",
                    )
                )
            replay = copy(enc.batch, dict(RUN=w), edits)
            replay(base, eye, g, False)
            export = copy(Q.capture, dict(root=lambda n: w, cache=w), [("5000", str(size))])
            export(m, g)
            h = np.load(w / f"features{g}.npy", mmap_mode="r")
            valid = meta["valid"][ids] & ~meta["first"][ids]
            assert (valid.sum(1) == size).all()
            lane, j = np.where(valid)
            aa = ids[lane]
            dest = np.empty((len(ids) * size, 6, 256), np.float16)
            dest[:, :4] = h[aa, j - 1]
            dest[:, 4] = h[aa, j, 3]
            dest[:, 5] = h[aa, j, 0]
            take = lambda name: meta[name][ids][valid].reshape(len(ids), size)
            dest = dest.reshape(len(ids), size, 6, 256)
            np.savez(
                file,
                ids=ids,
                h=dest,
                life=take("life"),
                reward=take("reward"),
                dead=take("done"),
                act=meta["act"][aa, j - 1].reshape(len(ids), size),
            )
            print("stored", g, len(ids), flush=True)


def populate(m, training):
    if training:
        d = S.dataset(m, 28, 37)
    else:
        h = torch.empty(96, 2000, 6, 256, dtype=torch.float16)
        x = torch.zeros(96, 2000, device=DEV)
        d = types.SimpleNamespace(h=h, l=x.long(), r=x.float(), dead=x.bool(), act=x.long(), n=96)
    for g in range(28, 37) if training else range(4):
        with np.load(B / f"subset{g}.npz") as z:
            sel = z["ids"] + 24 * (g - 28 if training else g)
            d.h[sel] = torch.from_numpy(z["h"])
            for k, v in [("l", "life"), ("r", "reward"), ("dead", "dead"), ("act", "act")]:
                a = getattr(d, k)
                a[sel] = torch.as_tensor(z[v], device=DEV, dtype=a.dtype)
    d.first = d.l != torch.nn.functional.pad(d.l[:, :-1], (1, 0), value=-1)
    d.y = m.outcome.bin_of(d.r)
    return d


def train():
    m = I.model("control", DEV)
    tr = populate(m, True)
    dev = S.dataset(m, 37, 41)
    for seed in seeds:
        for tag in tags:
            S.fit(m, tr, dev, tag + "+balanced", seed)
    print("training finished", flush=True)


def unroll(m, d, short):
    s = copy(S.run_epoch, {}, [("5000", str(STEPS))]) if short else S.run_epoch
    scores = {}
    for tag in tags:
        for suffix in ("", "+balanced"):
            name = tag + suffix
            if not suffix and not short:
                scores[name] = np.stack([np.load(cache / f"alt_{tag}_{i}.npz")["intact"] for i in seeds])
                continue
            results = []
            for seed in seeds:
                net = S.Read(name).eval().to(DEV)
                net.load_state_dict(
                    torch.load(S.path(name, seed).with_suffix(".pt"), map_location=DEV, weights_only=True)
                )
                with torch.no_grad():
                    out, _ = s(m, net, d)
                results.append(out)
            scores[name] = np.stack(results)
            print(name, -scores[name].mean((0, 1, 2)), flush=True)
    return scores


def evaluate():
    m = I.model("control", DEV)
    d = populate(m, False)
    scores = unroll(m, d, True)
    np.savez_compressed(
        cache / "prospective.npz", **scores, reward=d.r.cpu().numpy(), done=d.dead.cpu().numpy()
    )
    del d
    alt = unroll(m, S.dataset(m, 9, 13), False)
    np.savez_compressed(cache / "balanced_alt.npz", **alt)
    grade()


def grade():
    out = {}
    raw = {}
    for dataset in ("prospective", "dev", "balanced_alt"):
        if dataset == "dev":
            vals = {
                t + k: np.stack([np.load(S.path(t + k, i).with_suffix(".npz"))["intact"] for i in seeds])
                for t in tags
                for k in ("", "+balanced")
            }
        else:
            vals = dict(np.load(cache / (dataset + ".npz")))
        masks = assess.meta() if dataset == "dev" else (assess.oldmeta() if dataset == "balanced_alt" else {})
        series = {k: vals[k].sum(3, dtype=float) for k in vals if k.startswith("percept")}
        for t in ("percept", "percept+latent"):
            series[t + "_oldgain"] = series[t] - series["percept+none"]
            series[t + "_newgain"] = series[t + "+balanced"] - series["percept+none+balanced"]
            series[t + "_change"] = series[t + "_newgain"] - series[t + "_oldgain"]
            series[t + "_absolute"] = series[t + "+balanced"] - series[t]
        table = {}
        n = 24 if dataset == "prospective" else 96
        w = np.random.default_rng(818112).multinomial(n, np.full(n, 1 / n), 10000)
        for tag, v in series.items():
            if masks:
                pieces = {name: np.sum(v * sel, 2) for name, sel in masks.items()}
            else:
                m = v.mean(2).reshape(3, 4, 24)
                pieces = dict(
                    zip(
                        ("standard", "clocks", "damage", "both", "clock_cost", "interaction", "all"),
                        [
                            m[:, 0],
                            m[:, 1],
                            m[:, 2],
                            m[:, 3],
                            m[:, 1] - m[:, 0],
                            m[:, 3] - m[:, 2] - m[:, 1] + m[:, 0],
                            m.mean(1),
                        ],
                    )
                )
            totals = {}
            for name, z in pieces.items():
                count = masks[name].sum(1) if masks else np.ones(n)
                den = w @ count
                b = (w @ z.mean(0))[den > 0] / den[den > 0]
                totals[name] = dict(
                    n=int(count.sum()),
                    mean=float(z.mean(0).sum() / count.sum()),
                    seeds=(z.sum(1) / count.sum()).tolist(),
                    ci=np.quantile(b, [0.0125, 0.9875]).tolist(),
                    wins=int((z.mean(0) > 0).sum()),
                )
                raw[dataset + "__" + tag + "__" + name] = np.c_[z.mean(0), count]
            table[tag] = totals
        out[dataset] = table
        print(dataset, table["percept_newgain"]["all"], flush=True)
    S.save("balance", out)
    np.savez_compressed(R / "balance.npz", **raw)


if __name__ == "__main__":
    task = sys.argv[1]
    if task != "grade":
        setup()
    dict(encode=encode, train=train, eval=evaluate, grade=grade)[task]()
