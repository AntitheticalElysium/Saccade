"""Read-only full-world tests of the completed continuations against their common parent."""

from pathlib import Path
import sys, json, time, gc, hashlib
import numpy as np
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
S = HERE.parent / "20261227_ap1_shared"
PARENT = HERE.parents[1] / "saccade_ap1_shared_craftax" / "p1_world1" / "ckpt_10.pt"
sys.path.insert(0, str(S))
import forecast as F


def digest(path):
    with path.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def locations(tag):
    assert tag.isalnum()
    out = HERE / "run" / tag / "world"
    out.mkdir(exist_ok=True, parents=True)
    path = (HERE / "run" / tag / "actors.pt") if tag != "fixture" else PARENT
    stamp = out / "tested.json"
    meta = dict(model=digest(path), parent=digest(PARENT))
    if stamp.is_file():
        assert json.loads(stamp.read_text()) == meta
    else:
        assert not any(out.iterdir())
        stamp.write_text(json.dumps(meta))
    return out, path, meta


def check(path, torch, meta):
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if path == PARENT:
        assert ck["state"]["frames"] == 25600000
    else:
        assert ck["origin"]["parent"] == meta["parent"] and ck["origin"]["turn"] == 1250
        assert ck["state"]["frames"] == 26_880_000
    return ck


def forecast(tag):
    out, path, meta = locations(tag)
    n = 2 if tag == "fixture" else 72
    p, x = F.setup("new", 10)
    check(path, p.torch, meta)
    p.snap = path
    with patch.object(F, "setup", lambda *args: (p, x)), patch.object(F, "R", out):
        F.score("new", 10, n)
    import outcomes as O

    grab = O.gather

    def fetch(role, age, subset=None):
        if role == "parent":
            return grab("new", 10, subset)
        assert role == "new"
        with patch.object(O, "R", out):
            return grab("new", 10, subset)

    def store(name, data):
        data.update(tag=tag, hashes=meta, new_frames=25_600_000 if tag == "fixture" else 26_880_000)
        if tag == "fixture":
            for k in ("reward", "continuation"):
                for v in data[k].values():
                    assert np.max(np.abs(v["better"])) < 1.0e-6
        O.save(tag + "_drift_outcomes", data)

    original = O.save

    def keep(name, data):
        with patch.object(O, "save", original), patch.object(O, "D", HERE):
            store(name, data)

    with patch.object(O, "gather", fetch), patch.object(O, "save", keep):
        both = np.linspace(0, 71, n, dtype=int) if n < 72 else None
        O.compare(10, "parent", 10, both)


def visual(tag):
    out, path, meta = locations(tag)
    from spatial_read import context

    torch, _, _, judge, m, _ = context("cuda", "new", 10)
    del m
    check(path, torch, meta)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(0.85)
    blob = out / "places.npz"
    if not blob.exists():
        tmp = out / "scoring.npz"
        judge.read(path, tmp)
        tmp.replace(blob)
    with np.load(blob) as data:
        x = data["rows"].astype(float)
    assert x.shape == (359081, 10) and np.isfinite(x).all()
    import views

    initial = views.scores

    def rows(dev, role, age, n):
        if role == tag:
            return x
        return initial(dev, role, age, n)

    with patch.object(views, "scores", rows), patch.object(views, "D", HERE):
        views.run(f"cuda_{tag}_10", "cuda_new_10", 144)
    assert digest(path) == meta["model"]


def monitor(tag):
    out, path, meta = locations(tag)
    import base as B

    TR = B.TR
    torch = B.torch
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.85)
    ck = check(path, torch, meta)
    cfg = ck["cfg"]
    mode = json.loads((S / "decision.json").read_text())["settings"]
    data = B.D.load_split(cfg)
    with B.install(mode):
        m = B.M.M0(cfg).eval().requires_grad_(False).cuda()
        m.load_state_dict(ck["model"])
        eps = data["train"]
        m.belief.recollection.room = max(sum(eps[j].T + 1 for j in w) for w in B.D.worlds(eps)) + 8 + 256
        start = time.monotonic()
        result = TR.monitor(m, cfg, data["monitor"])
        elapsed = time.monotonic() - start
    assert result["windows"] == 2000
    parent = json.loads((S / "training_summary.json").read_text())["new"][-1]
    compare = result["g1"] / parent["monitor"] - 1
    print("monitor", tag, result["g1"], "difference", compare, "seconds", elapsed)
    (HERE / f"{tag}_drift_g1.json").write_text(
        json.dumps(
            dict(epochs=ck["state"]["frames"], comparison=compare, hashes=meta, seconds=elapsed, results=result),
            allow_nan=False,
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    {"forecast": forecast, "visual": visual, "monitor": monitor}[sys.argv[1]](sys.argv[2])
