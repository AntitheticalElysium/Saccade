"""Blind replay of action tapes. The CPU examiner never loads a trained agent."""

from context import np, DIR, TR, save, torch
import sys, time
import classic
from archive_control import make_checker, BATCH


def audit(tag, n=16):
    sim = classic.simulator(BATCH)
    jax = sim[1]
    tapes = jax.numpy.concatenate([classic.keys(jax, i, BATCH) for i in range(n)], axis=1)
    src = DIR / tag / "classic_16"
    st = TR.file_sha256(DIR / tag / "actors.pt")
    start = time.monotonic()
    replay = make_checker(sim)
    arms = {x.name.rsplit("_", 1)[0] for x in src.glob("*.npz")}
    report = {}
    for arm in sorted(arms):
        pieces = []
        for b in range(n):
            with np.load(src / f"{arm}_{b}.npz") as z:
                assert str(z["parent"]) == st and int(z["seed"]) == b
                pieces.append({k: z[k] for k in ("action", "ach", "valid", "done", "reward")})
        samples = {k: np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
        values = replay(samples, tapes[0], tapes[1:])
        report[arm] = dict(
            verified=int(samples["valid"].sum()),
            mean=float(values["raw"].mean()),
            discounted=float(values["discounted"].mean()),
        )
        for tool in ("wood", "stone"):
            report[arm][tool] = {
                k: int(values[tool + "_" + k].sum())
                for k in ("able", "achieved", "attempts", "immediate", "missing_resources", "no_table")
            }
        print(arm, report[arm]["verified"], round(time.monotonic() - start, 2), flush=True)
    assert set(report) >= {k + "_predictive" for k in ("packed", "late", "carry", "split")}
    save(
        tag + "_replay",
        dict(worlds=n * BATCH, total=int(sum(k["verified"] for k in report.values())), hash=st, actors=report),
    )
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    audit(sys.argv[1])
