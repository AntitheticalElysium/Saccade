"""A single check of the two complementary effects. No other changes of exposures, budgets or weights."""

from base30 import np, torch, TR, GPU, sha, HERE, RUN, save, replacement
from unittest.mock import patch
import channel30 as A
import axes30 as X
import later30 as Y
import scan_cues30 as U
import gc, sys, json


def recipe():
    z = Y.recipe()
    assert json.loads((HERE / "later_check.json").read_text())["design"] == z
    assert json.loads((HERE / "axes_check.json").read_text())["settings"] == X.book()
    z["arms"] = [A.label("joined", "full", s) for s in A.SEEDS]
    z["second"] = X.sources()
    z["combination"] = sha(__file__)
    return z


def create(key, seed):
    assert key == "joined"
    return X.Candidate("common", seed)


fit = replacement(
    A.learn,
    [
        ('json.loads((HERE / "channel.json").read_text())', "recipe()"),
        ("source=sha(__file__)", 'source=sha(__file__), joint=book["combination"]'),
    ],
    Candidate=create,
    recipe=recipe,
    one=Y.change,
)

original = U.getnet


def trained(run):
    if not run.startswith("joined_"):
        return original(run)
    src = RUN / ("scan_" + run + ".pt")
    receipt = json.loads((HERE / ("scan_train_" + run + ".json")).read_text())
    assert receipt["receipt"] == sha(src) and receipt["joint"] == sha(__file__)
    record = torch.load(src, map_location="cpu", weights_only=True)
    assert (
        record["key"] == run
        and len(record["rows"]) == 720
        and record["book"] == recipe()
    )
    net = create("joined", int(run.split("_")[-1])).to(A.DEV)
    net.load_state_dict(record["weights"])
    return net.eval(), receipt["receipt"]


def record(k, d):
    assert k.startswith("scan_revised_")
    d["source"]["combination"] = sha(__file__)
    save(k.replace("scan_revised", "both_revised"), d)


def study():
    import stable

    TR.pin_kernels()
    torch.use_deterministic_algorithms(True)
    for seed in A.SEEDS:
        with stable.use():
            m = fit("joined", "full", seed)
        A.testmodel(m, A.label("joined", "full", seed))
        del m
        gc.collect()
    with patch.object(U, "getnet", trained), patch.object(U, "save", record):
        U.run(
            ["joined_full", "common_full", "later_full"],
            ["dev_poor", "probe_poor", "dev_good"],
        )


def results():
    import scan_review as S
    from late_score30 import metrics, case

    keys = [k + "_full" for k in ("reference", "pooled", "later", "common", "joined")]
    a = S.evaluate(keys, A.SEEDS)
    pairs = {}
    for m in S.SCALES:
        p, q = case("joined", m), case("common", m)
        pairs[m] = {s: metrics(p[s], q[s]) for s in p}
    save("crossed_comparison", dict(original=a, holding=pairs, source=sha(__file__)))


if __name__ == "__main__":
    if sys.argv[1] == "study":
        assert GPU
        study()
    else:
        results()
