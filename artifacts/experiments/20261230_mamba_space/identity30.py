"""An unchanged trained world and the earlier fixed pair test. CPU only. No rerendering or new tasks."""

import numpy as np, torch, sys, time, json, hashlib, gc
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parent
G = BASE.parent / "20261228_geometry_belief"
sys.path.insert(0, str(G))
import terminal_final as V
import trace_swap as X
from trace_swap import TR, M, D, N, Z, records
import trace_score as S
import hint, hint_decoder
from survey import turn, PICK
from variants import replacement

DEST = BASE / "run" / "identity"
assert V.T.N is N and not torch.cuda.is_available()


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, record):
    file = BASE / (name + ".json")
    tmp = file.with_suffix(".part")
    tmp.write_text(
        json.dumps(record, indent=1, allow_nan=False, default=lambda x: x.tolist())
        + "\n"
    )
    tmp.replace(file)


class Subject:
    def __init__(self, k):
        self.net, self.cfg, self.details = (
            V.final_snapshot(10) if k == 10 else N.network(k)
        )
        self.fn, self.clear, self.states = Z.hooks(self.net)

    @torch.no_grad()
    def answer(self, c, ix):
        net = self.net
        self.clear()
        obs, emb = X.sensory(net, c)
        with patch.object(M.FunctionalMamba3, "forward", self.fn):
            pre, real, store = TR.live(net, self.cfg, c, obs, emb, None, gen=None)
        a = self.states(ix)
        y = real[0, PICK[ix]]
        assert a.shape == (len(ix), 24, 64, 64) and y.shape == (len(ix), 256)
        self.clear()
        return a.half().flatten(1).numpy(), y.numpy()

    def pair(self, pack):
        l, r, meta = pack
        a, b = (self.answer(c, meta["indices"]) for c in (l, r))
        return {**meta, "mat": np.stack([a[0], b[0]]), "out": np.stack([a[1], b[1]])}


def cases(part):
    local = part == "calibrate"
    seq = G / "counterfactual.json" if local else X.FILE
    for name, v in json.loads(seq.read_text())["cases"].items():
        if not any(v["never"]):
            continue
        g, j = v["group"], v["slot"]
        assert name == f"{g}-{j}"
        yield name, v, (X.OUT if local else X.DATA) / "material" / (name + ".npz")


def queries(v):
    b = v["bearings"]
    dx = hint.unit(b[:, 0] - b[:, 1])
    score = np.zeros((len(b), 6, 2))
    score[:, v["i"]] = dx
    score[:, v["l"]] = -dx
    return np.stack(
        [
            hint.unit(x.reshape(len(b), -1))
            for x in (score, turn(v["orientation"][:, None], score))
        ],
        1,
    )


def calibrate(source, kind):
    a = np.concatenate([v[kind][0] for v in source])
    b = np.concatenate([v[kind][1] for v in source])
    q = np.concatenate([queries(v) for v in source])
    expected = hint.inputs(5, kind)
    groups = np.concatenate(
        [np.full(len(v["t"]), v["group"] * 24 + v["j"]) for v in source]
    )
    assert np.array_equal(groups, expected[3])
    assert a.shape == expected[0].shape and b.shape == a.shape
    labels = {k: q[:, i] for i, k in enumerate(["body", "initial"])}
    assert max(abs(labels[k] - expected[2][k]).max() for k in labels) < 1e-7
    del expected
    with patch.object(hint, "inputs", lambda k, s: (a, b, labels, groups)):
        weights, checks = hint_decoder.fit(10, kind)
    return {**weights}, checks


def book(source):
    ret, tests = {}, {}
    for kind in ("mat", "out"):
        w, t = calibrate(source, kind)
        ret.update(w)
        tests.update(t)
    return ret, tests


def project(v, w, k=10):
    row = {s: x for s, x in v.items() if s not in ("mat", "out")}
    for kind in ("mat", "out"):
        mat = np.concatenate([w[f"{kind}{k}_{f}"] for f in ("body", "initial")], 1)
        z = v[kind].astype(float) @ mat
        row["s5_" + kind] = z.reshape((2, len(v["t"]), 2, 12))
    return row


# Preserve the earlier statistics exactly. Omit the additional earlier checkpoint, crossovers, and control arms.
evaluate = replacement(
    S.score,
    [
        ('longest_replay_gap=max(float(r["s5_identity"]) for r in records),', ""),
        (
            'for key in ["s5_mat", "s5_unrounded", "s5_out", "s5_nothing", "s2_mat", "s2_unrounded", "s2_out"]:',
            'for key in ["s5_mat", "s5_out"]:',
        ),
        ('cube = data("s5_cross", 1)', 'return out\n    cube = data("s5_cross", 1)'),
    ],
)


def validate():
    original = json.loads((G / "trace_repeat.json").read_text())
    values = evaluate(S.table())
    for field in values["scores"]:
        assert values["scores"][field] == original["scores"][field]
    subject = Subject(5)
    gaps = {}
    with np.load(X.DATA / "ridge.npz") as W:
        for name, v, _ in cases("calibrate"):
            if name not in ("3-4", "5-4"):
                continue
            old = subject.pair(records(v, True))
            current = project(old, W, 5)
            with np.load(X.DATA / "answers" / (name + ".npz")) as data:
                gaps[name] = max(
                    abs(data[key] - current[key]).max() for key in ("s5_mat", "s5_out")
                )
    assert len(gaps) == 2 and max(gaps.values()) < 1.0e-7
    save(
        "identity_check",
        dict(
            source=digest(__file__),
            scoring=digest(G / "trace_score.py"),
            control=digest(G / "trace_repeat.json"),
            checked=values["questions"],
            gaps=gaps,
        ),
    )
    print("verified", gaps, flush=True)


def provenance():
    return {
        p.name: digest(p)
        for p in [
            Path(__file__),
            *(
                G / (k + ".py")
                for k in (
                    "native",
                    "inside",
                    "trace_swap",
                    "hint",
                    "hint_decoder",
                    "terminal_final",
                    "trace_score",
                    "all_state",
                )
            ),
            X.FILE,
            G / "counterfactual.json",
        ]
    }


def run():
    assert json.loads((BASE / "identity_check.json").read_text())["source"] == digest(
        __file__
    )
    DEST.mkdir(exist_ok=True)
    subject = Subject(10)
    info = provenance()
    info["model"] = subject.details["model"]
    totals = {}
    weights = None
    checks = None
    start = time.monotonic()
    for part in ("calibrate", "replicate"):
        batch = []
        for i, (name, v, source) in enumerate(cases(part)):
            fn = DEST / (name + ".npz")
            meta = json.dumps(dict(terms=info, factual=digest(source)), sort_keys=True)
            if not fn.exists():
                pack = records(v, part == "calibrate")
                row = {}
                if pack is not None:
                    z = subject.pair(pack)
                    assert np.min(z["t"] - z["last_change"]) >= 65
                    if part == "replicate":
                        row = project(z, weights)
                    else:
                        row = z
                with fn.with_suffix(".part").open("wb") as stream:
                    np.savez(stream, meta=meta, **row)
                fn.with_suffix(".part").replace(fn)
            with np.load(fn) as f:
                assert str(f["meta"]) == meta
                if "t" in f:
                    batch.append(dict(f, id=name))
            if i % 5 == 0:
                print(
                    part, i, len(batch), round(time.monotonic() - start, 1), flush=True
                )
            D.shard.cache_clear()
            gc.collect()
        n = sum(len(v["t"]) for v in batch)
        totals[part] = [len(batch), n]
        if part == "calibrate":
            assert totals[part] == [24, 404]
            weights, checks = book(batch)
            print("training complete", n, checks, flush=True)
        else:
            assert totals[part] == [83, 1381]
            score = evaluate(batch)
            score["scores"] = {k[3:]: w for k, w in score["scores"].items()}
            save(
                "identity_final",
                dict(
                    record=info,
                    tasks=totals,
                    checks=checks,
                    final=score,
                    measure="frozen linear counterfactual assignment",
                ),
            )
            print("test complete", n, score["scores"]["mat"]["body"], flush=True)
        del batch


if __name__ == "__main__":
    validate() if sys.argv[1] == "check" else run()
