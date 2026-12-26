"""Report paired command effects. Unit of independence is the whole game world."""

from pathlib import Path
import sys, json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261226_memory_review"))
from paired import estimate

ARMS = ("packed", "carry", "split", "late")
EXPANDED = ARMS + ("parallel", "carry_direct", "split_skip", "early")
PAIRS = [(1, 0), (2, 3), (2, 0), (0, 3), (1, 3)]
EXTRAS = [(4, 0), (1, 4), (5, 1), (6, 2), (6, 1), (2, 5), (1, 7), (3, 7)]


def gather(base, n):
    rows = []
    which = set()
    for i in np.linspace(0, 143, n, dtype=int):
        with np.load(base / f"{i:03d}.npz") as x:
            assert int(x["world"]) == i and tuple(x["arms"]) in (ARMS, EXPANDED)
            which.add(str(x["parent"]))
            data = {k: x[k] for k in x.files if k not in ("world", "arms", "parent")}
        assert np.isfinite(data["agent"]).all()
        assert not np.any(data["keep"] & (data["action"] > 16))
        assert np.allclose(data["prob"].sum(-1), 1)
        data["world"] = np.full(len(data["t"]), i)
        rows.append(data)
    assert len(which) == 1
    return {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}, which.pop()


def stats(x):
    logits = x["agent"].astype(float)
    avg = logits - logits.max(-1, keepdims=True)
    logp = avg - np.log(np.exp(avg).sum(-1, keepdims=True))
    choice = logits.argmax(-1)
    assert choice.shape in ((len(logits), 4, 3), (len(logits), 8, 3))
    forecast = x["prob"][:, None, None, :]
    ce = -np.sum(forecast * logp, axis=-1)
    entropy = -(forecast * np.log(forecast.clip(1e-300))).sum(-1)
    kl = ce - entropy
    nll = -np.take_along_axis(logp, x["action"][:, None, None, None], -1)[..., 0]
    right = (choice == x["action"][:, None, None]).astype(float)
    top = (choice == x["best"][:, None, None]).astype(float)
    fav = np.take_along_axis(forecast, choice[..., None], -1)[..., 0]
    assert np.all(kl >= -1e-8)
    rx = dict(
        nll=nll[:, :, 0],
        accuracy=right[:, :, 0],
        teacher_kl=kl[:, :, 0],
        mode=top[:, :, 0],
        expected_match=fav[:, :, 0],
        memory_nats=nll[:, :, 2] - nll[:, :, 0],
        memory_pp=right[:, :, 0] - right[:, :, 2],
        memory_expected=ce[:, :, 2] - ce[:, :, 0],
        off_changed=(choice[:, :, 0] != choice[:, :, 2]).astype(float),
        early_nll=nll[:, :, 1],
        early_right=right[:, :, 1],
        revision_nats=nll[:, :, 1] - nll[:, :, 0],
        revision_correct=right[:, :, 0] - right[:, :, 1],
        changes=(choice[:, :, 0] != choice[:, :, 1]).astype(float),
    )
    return rx


def verify():
    # A deterministic command and a uniform teacher separate sampling
    # noise from expected loss. A no-op intervention has exactly zero effect.
    n = 51
    y = np.arange(n) % 17
    x = dict(agent=np.zeros((n, 4, 3, 17)), action=y, best=y, prob=np.eye(17)[y])
    x["agent"][np.arange(n), 0, :, y] = 2.0
    x["agent"][:, 1, 0] = x["agent"][:, 0, 0]
    s = stats(x)
    assert np.all(s["accuracy"][:, 0] == 1)
    assert np.allclose(s["nll"], s["teacher_kl"])
    assert np.allclose(s["memory_nats"][:, 0], 0.0) and (s["memory_nats"][:, 1] > 0.0).all()
    assert np.allclose(s["early_nll"][:, 1], np.log(17))
    x["prob"][:] = 1 / 17
    s = stats(x)
    assert (s["teacher_kl"][:, 0] > 0.0).all() and np.allclose(s["teacher_kl"][:, 2], 0.0)
    print("matched decision contrasts checked")


def run(tag, n=24, steps=8):
    base = HERE / "run" / tag / f"panel_{n}_{steps}"
    x, key = gather(base, n)
    s = stats(x)
    summarize(tag, n, steps, x, key, s)


def summarize(tag, n, steps, x, key, s):
    groups = dict(
        all=x["keep"],
        old=x["keep"] & (x["need"] == 0),
        recent=x["keep"] & (x["need"] == 1),
        agreed_change=x["keep"] & (x["need"] == 0) & (x["surprise"] > 0.1),
        move=x["keep"] & (x["action"] >= 1) & (x["action"] <= 4),
        interact=x["keep"] & (x["action"] == 5),
        build=x["keep"] & (x["action"] >= 7),
        outcome=x["keep"] & (x["r"] != 0),
        first_life=x["keep"] & (x["life"] == 0),
        other_life=x["keep"] & (x["life"] > 0),
    )
    variants = ARMS if s["nll"].shape[1] == 4 else EXPANDED
    result = dict(file=key, worlds=n, commands=len(x["keep"]), groups={}, variants=variants)
    for name, on in groups.items():
        worlds = x["world"][on]
        if on.sum() < 15 or len(np.unique(worlds)) < 4:
            continue
        byarm = {}
        for j, a in enumerate(variants):
            use = [
                k
                for k in s
                if a not in ("early", "late")
                or k not in ("early_nll", "early_right", "revision_nats", "revision_correct", "changes")
            ]
            byarm[a] = dict(zip(use, estimate([s[k][on, j] for k in use], worlds)))
        pairs = {}
        for i, j in PAIRS + ([] if variants == ARMS else EXTRAS):
            use = ["nll", "accuracy", "teacher_kl", "mode", "memory_nats", "memory_expected"]
            v = [s[k][on, i] - s[k][on, j] for k in use]
            pairs[variants[i] + "_minus_" + variants[j]] = dict(zip(use, estimate(v, worlds)))
        result["groups"][name] = dict(n=int(on.sum()), worlds=len(np.unique(worlds)), agents=byarm, contrasts=pairs)
        if name in ("all", "old", "recent"):
            print(
                name,
                int(on.sum()),
                "NLL",
                np.round(s["nll"][on].mean(0), 4),
                "right",
                np.round(s["accuracy"][on].mean(0), 4),
            )
            for k in list(pairs)[:2]:
                print(k, np.round(pairs[k]["nll"], 4), np.round(pairs[k]["accuracy"], 4))
    (HERE / f"{tag}_{n}_{steps}_decisions.json").write_text(
        json.dumps(result, indent=1, allow_nan=False, default=lambda a: a.tolist()) + "\n"
    )


if __name__ == "__main__":
    verify()
    if len(sys.argv) > 1:
        run(sys.argv[1], *map(int, sys.argv[2:]))
