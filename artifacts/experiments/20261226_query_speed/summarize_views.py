"""Compare identical frozen target cells under alternative retrieval rules."""

from records import load, D, np, save, bootstrap, ci, estimate


def assemble(world):
    archive = load(world, 2, "how-denoiser")
    games = np.unique(archive["rows"][:, 0].astype(int))
    pieces = [dict(np.load(D / "run" / f"view_{world}_{i}.npz")) for i in games]
    a = np.concatenate([u["rows"] for u in pieces]).astype(float)
    names = list(pieces[0]["names"])
    ev = archive["rows"]
    assert np.array_equal(a[:, :3], ev[:, :3]) and len(games) == 48
    joint = {}
    for target, source in [("normal", "as it is"), ("heat50", "best only"), ("unchained", "chain cut")]:
        l = a[:, 3 + names.index(target)]
        r = ev[:, 3 + list(archive["names"]).index(source)]
        joint[target] = dict(
            corr=np.corrcoef(l, r)[0, 1], max=float(abs(l - r).max()), rmse=float(np.sqrt(((l - r) ** 2).mean()))
        )
        assert joint[target]["corr"] > 0.99, joint[target]
    results = {}
    for k, label in enumerate(["visible", "hidden", "across", "changed", "angled", "unseen"]):
        on = a[:, 2] == k
        if not np.any(on):
            continue
        x = a[on]
        ix = x[:, 0]
        unique, j = np.unique(ix, return_inverse=True)
        meta = results[label] = dict(cells=len(ix), worlds=len(unique))
        for q, y in (("all", x[:, 3 : 3 + len(names)]), ("pure", x[:, 3 + len(names) :])):
            loss = np.stack([np.bincount(j, o) for o in y.T], axis=1)
            sim = bootstrap(len(unique)) @ loss
            meta[q] = {n: ci(z / sim[:, 0] - 1.0) for n, z in zip(names, sim.T)}
        print(world, label, len(ix), " ".join(f"{n} {row[0] * 100:.2f}" for n, row in meta["all"].items()))
    z = np.vstack([p["counts"] for p in pieces])
    who = np.repeat(games, [len(p["counts"]) for p in pieces])
    votes = {}
    for k, label in [(-1, "all"), (1, "hidden"), (3, "revised"), (4, "angled")]:
        match = (z[:, 0] == k) if k >= 0 else np.full(len(z), True)
        if match.any():
            votes[label] = dict(
                n=match.sum(),
                **dict(
                    zip(("offered", "distinct", "ahead_null", "strong", "abstain", "top"), estimate(z[match, 2:].T, who[match]))
                ),
            )
    print("votes", votes.get("all"))
    save("views_" + world, dict(native=joint, groups=results, votes=votes, normalization_check=max(v["maxerr"] for v in pieces)))


if __name__ == "__main__":
    import sys

    for w in sys.argv[1:]:
        assemble(w)
