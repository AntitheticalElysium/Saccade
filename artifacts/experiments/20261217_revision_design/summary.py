"""Summarize world-level opportunity counts. Intervals describe this design sample only."""

from census import ROOT, BINS
import numpy as np
import json

X = dict(np.load(ROOT / "counts.npz"))
weights = np.array(
    [m["time_share"] for m in json.loads((ROOT / "transition_shares.json").read_text()).values()]
)
assert abs(weights.sum() - 1) < 1e-9
RATES = dict(
    load=("over", "steps"),
    archive_load=("archive_over", "archive"),
    flushed_load=("archive_over_flush", "archive"),
    changed_load=("witness_over", "witnessed"),
    prevalence=("witnessed", "archive"),
    first_stale_pose=("first_stale_pose", "events"),
    first_over=("first_over", "events"),
    over_512=("over_512", "archive"),
    over_1024=("over_1024", "archive"),
    first_late=("first_late", "events"),
    first_prior_life=("first_prior_life", "events"),
    first_unrefreshed=("first_life_unrefreshed", "events"),
    stale_episode=("stale_pose_events", "events"),
    natural_share=("external_unique", "events"),
    passive_share=("passive_unique", "events"),
    return_per_million=("witnessed", "steps"),
    passive_per_million=("passive_unique", "steps"),
    attempt_pairs_per_million=("paired_later", "steps"),
)
for k in "passive_return direct_return external_return other_return one_sighting three_sightings prior_life last_prior_life stale_pose new_pose no_post cross_view change_of_life_one cross_one recent_update late_update after_last_256".split():
    RATES[k] = (k, "witnessed")
for n in [64, 256]:
    for k in ["phase_", "first_phase_", "last_phase_", "first_phase_last_"]:
        RATES[k + str(n)] = (k + str(n), "events" if k.startswith("first") else "witnessed")


def get(tag):
    names = list(X["dev_names"])
    dev = tag == "dev"
    groups = ["dev"] if dev else [tag + str(i) for i in range(4)]
    ns = np.stack([X[g + "_counts"] for g in groups])
    pop = np.array([1.0]) if dev else weights
    # Bootstrap whole worlds within player. Resampling indices are paired across law conditions.
    n = ns.shape[1]
    w = np.random.default_rng(1712480).multinomial(n, np.ones(n) / n, size=(len(pop), 4000))
    agg = (pop[:, None, None] * (w @ ns)).sum(0)
    full = pop @ ns.sum(1)
    counts = ns.sum((0, 1))

    def rate(v, k):
        num, den = RATES[k]
        scale = 100 / float(k.split("_")[-1]) if "phase_" in k else (1000000 if "per_million" in k else 100)
        return scale * v[..., names.index(num)] / v[..., names.index(den)]

    rates = {}
    for k in RATES:
        if dev and "per_million" in k:
            continue
        rates[k] = dict(estimate=float(rate(full, k)), ci=np.quantile(rate(agg, k), [0.025, 0.975]).tolist())
    by = {}
    for a, g in enumerate(groups):
        h = X[g + "_actions"].sum(0)
        r = ns[a].sum(0)
        c = dict(
            counts=dict(zip(names, r.tolist())),
            rates={k: float(rate(r, k)) for k in rates},
            examples={
                "do_stone": h[5, 4].tolist(),
                "table_grass": h[8, 2].tolist(),
                "all": h.sum((0, 1)).tolist(),
            },
        )
        if not dev:
            u = X[g + "_load"]
            assert (u > 256).sum() == c["counts"]["over"]
            c["medians"] = [float(np.median(u[:, lo:v])) for lo, v in zip(BINS, BINS[1:])]
            c["final"] = np.quantile(u[:, -1], [0.1, 0.5, 0.9]).tolist()
        by[g] = c
    contrasts = {}
    for family in ["active", "passive"]:
        h = sum(X[g + "_" + family].sum(0) for g in groups)
        contrasts[family] = dict(
            by_prior=h.sum(0).tolist(),
            total=h.sum((0, 1)).tolist(),
            command_prior_pairs=int(np.minimum(h[:, :, 0], h[:, :, 1]).sum()),
        )
        if family == "active":
            contrasts[family]["single_pairs"] = int(np.minimum(h[:, :, 2], h[:, :, 3]).sum())
    return dict(
        contrasts=contrasts,
        raw=dict(zip(names, counts.tolist())),
        positive_worlds=dict(zip(names, (ns > 0).sum((0, 1)).tolist())),
        rates=rates,
        group=by,
    )


def transport():
    path = ROOT.parent / "20261217_phase1_evidence"
    eff = json.loads((path / "effects.json").read_text())
    ds = np.load(path / "paired.npz")
    q = "changed_"
    out = {}
    for j, k in enumerate(["primary", "separate"]):
        keep = ds[q + "second"] == j
        out[k] = dict(consecutive=int((ds[q + "boundary"][keep] - ds[q + "before"][keep] == 1).sum()))
        for arm in ["latest", "latest_pose", "AB"]:
            c = eff[k]["hit"][arm]["difference"]
            s = eff["stable_" + k]["hit"][arm]["difference"]
            out[k][arm] = dict(
                changed=c,
                stable=s,
                threshold=(-s / (c - s) if s < 0 else None),
                s1=100 * (2434 * c + (35487 - 6 - 2434) * s) / (35487 - 6),
            )
    return out


if __name__ == "__main__":
    doc = {k: get(k) for k in ["dev", "origin", "yield"]}
    doc.update(weights=weights.tolist(), transport=transport())
    (ROOT / "results.json").write_text(json.dumps(doc, allow_nan=False, indent=1) + "\n")
    print("wrote results")
