"""Identical deployment of the two saved movement-only observers that learned from older confidence emissions."""

import sys, json, hashlib
from unittest.mock import patch
from base29 import RUN, HERE, torch, np, GPU, SHA, save, sha
import core29 as C
import evaluate29 as E
import silent29 as S

KEYS = {"period1": 1381, "period2": 2227}
CONFIG = "historical.json"


def source(key):
    return RUN / f"period_owed_{KEYS[key]}.pt"


def build():
    doc = S.plan()
    doc["label"] = "historical"
    doc["arms"] = {k: dict(seed=n) for k, n in KEYS.items()}
    doc["inputs"]["deferred"] = {k: sha(source(k)) for k in KEYS}
    doc["inputs"]["sensitivity"] = sha(__file__)
    return doc


def head(key):
    params = torch.load(source(key), weights_only=True, map_location="cpu")
    params["power"] = params.pop("alpha")
    assert params["power"].item() == 1 and torch.count_nonzero(params["listen.weight"]) == 0
    h = C.frame29.Estimate("local", 1.0)
    h.load_state_dict(params)
    return h.eval().requires_grad_(False)


def loaded(config, key, step=None):
    assert config == CONFIG and step is None
    net, _, _, _ = S.open_original("study.json", "parent")
    sig, arm, _ = E.roots(config, key)
    assert sig == build()
    dig = hashlib.sha256((SHA + sha(source(key)) + sha(__file__)).encode()).hexdigest()
    return net, head(key).to(C.DEV), arm, dig


@torch.no_grad()
def verify():
    assert not GPU
    import metric29 as M

    torch.manual_seed(1840)
    results = {}
    data = C.block([(20, 3, "poor", 28439), (20, 11, "good", 28439)], total=960)
    for k in KEYS:
        with patch.object(C.B, "clock", M.ORG):
            h = head(k)
            reference = M.build("period")("local")
            reference.load_state_dict(torch.load(source(k), weights_only=True, map_location="cpu"))
            C.B.clock = M.ORG
            a = C.B.initial(2, "cpu", 8)
            b = C.B.initial(2, "cpu", 8)
            gap = []
            for s in range(0, 960, 64):
                split = C.section(data[1], s, s + 64)
                left = h.predict(a, split, h.encode(split, s), torch.randn(2, 64, 256))
                u, v = left.query()
                with patch.object(C.B, "clock", lambda t: M.ORG(t) * M.weight(reference.alpha)):
                    right = reference.predict(
                        b, split, reference.encode(split, s), torch.randn(2, 64, 256)
                    )
                    x, y = right.query()
                a, b = left.after(), right.after()
                gap.extend([float((u - x).abs().max()), float((v - y).abs().max())])
            assert max(gap) < 1.0e-5
            results[k] = max(gap)
    save("historical", build())
    save("historical_check", dict(source=sha(__file__), versions=results))
    print(results, flush=True)


def run(key, regimes):
    assert GPU
    assert json.loads((HERE / "historical_check.json").read_text())["source"] == sha(__file__)
    doc = build()
    assert doc == json.loads((HERE / CONFIG).read_text())
    with patch.object(E, "opened", loaded):
        for mode in regimes.split(","):
            E.work(CONFIG, key, mode, doc["evaluation"]["modes"]["main"], batch=2, reps=4)
            for g, j in E.cases("dev"):
                root = RUN / "evaluation-dev"
                a = root / f"historical-{key}" / f"{mode}-{g}-{j}.npz"
                b = root / "study-parent" / a.name
                with np.load(a) as x, np.load(b) as y:
                    for field in ("pose", "reward", "likelihood", "eye", "t"):
                        assert np.array_equal(x[field], y[field])
            print("reproduced original forecasts", key, mode, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        verify()
    else:
        run(*sys.argv[1:])
