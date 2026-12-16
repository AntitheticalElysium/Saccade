"""Game-level repeatability, forecast source of errors and independent noise. No tuning from DEV results."""

from .common import C, np, archive, dump, measure, log
from .dream_stats import same, survive
from .evaluate import cls


def repeat():
    g = dict(np.load(C.OLD / "stochastic.npz"))
    runs = [archive(name + "_paths") for name in ("mixed", "rep")]
    ep = runs[0]["ep"]
    for key in ("ep", "truth", "action", "origin", "reward", "code"):
        np.testing.assert_array_equal(runs[0][key], runs[1][key])
    assert not np.array_equal(runs[0]["historical_mean"], runs[1]["historical_mean"])
    actual = runs[0]["truth"]
    act = runs[0]["action"]
    data = []
    ref = g["step"][:, 1:]
    live = survive(g["end"][:, 1:])
    supply = live & survive(~same(ref, actual[:, None]))
    n = supply.sum(1)
    freq = ((cls(ref, runs[0]["code"][0])[..., None] == np.arange(5)) & supply[..., None]).sum(1) / n.clip(1)[
        ..., None
    ]
    known = (n >= 32) & (act > 0) & (act <= 4)
    for r in runs:
        v = {}
        anchor = survive(r["historical_death"]) & survive(~same(actual, r["historical_step"])) & known
        for j, name in enumerate(("historical", "retina", "world")):
            stem = name + "_"
            step = r[stem + "step"]
            prev = survive(r[stem + "death"])
            match = same(step, actual)
            first = (~match) & survive(~match) & prev
            pose = (step - actual).cumsum(1)
            support = (same(step[:, None], ref) & supply).any(1)
            q = r["historical_logs"][:, :, j].astype(float)
            p = np.exp(q)
            expectation = np.take_along_axis(freq, p.argmax(-1)[..., None], -1)[..., 0]
            v[name] = dict(
                all_alive=~first.any(1),
                unsupported=(first & ~support).any(1),
                pose4=(pose[:, 3] == 0).all(1),
                pose8=(pose[:, 7] == 0).all(1),
                pose=(pose[:, -1] == 0).all(1),
                match=match,
                camera=r[stem + "camera"],
                ground=r[stem + "ground"],
                error=r[stem + "return_error"],
                death=r[stem + "death"].any(1),
                any_valid_departure=(~same(step[:, None], ref) & prev[:, None] & live).any(-1).mean(1),
                joint_failure=(first & ~r[stem + "camera"]).sum(1),
                nll=-(q.clip(-28) * freq).sum(-1),
                brier=((p - freq) ** 2).sum(-1),
                expected=(p * freq).sum(-1),
                confidence=p.max(-1),
                actual=expectation,
                anchor=anchor,
            )
        data.append(v)
    pooled = {}
    for name in data[0]:
        pooled[name] = {k: np.stack([d[name][k] for d in data], 1) for k in data[0][name]}
    metrics = {}
    timing = np.arange(15)[None, None, :]
    for name in pooled:
        row = pooled[name]
        match = pooled["historical"]
        cond = match["anchor"]
        agreed = (freq.max(-1) == 1)[:, None]
        high = row["confidence"] > 0.99
        common = {}
        for group, m in [
            ("first", timing == 0),
            ("later", timing >= 1),
            ("unanimous_later", agreed & (timing >= 1)),
            ("divided_later", ~agreed & (timing >= 1)),
            ("all", timing >= 0),
        ]:
            common[group] = {
                key: measure(ep, row[key], cond & m, match[key])
                for key in ("nll", "brier", "confidence", "actual", "expected")
            }
            common[group]["very_confident"] = measure(ep, row["actual"], cond & m & high)
        metrics[name] = dict(
            fixed=common,
            **{
                k: measure(
                    ep, value, ((act > 0) & (act <= 4))[:, None, :] if k == "match" else None, match[k]
                )
                for k, value in row.items()
                if k not in ("anchor", "nll", "brier", "confidence", "expected", "actual")
            },
        )
        log(name, metrics[name]["pose"], metrics[name]["fixed"]["all"]["nll"])
    dump("replication", metrics)


if __name__ == "__main__":
    repeat()
