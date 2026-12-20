"""Pool equal panels by common slot, never treating a reused noise tape as independent."""

from analysis import np, judge, ROOT


def main():
    a, b = [np.load(ROOT / (k + "_games.npz")) for k in ("motor", "second")]
    assert not set(a["ep"]) & set(b["ep"])
    assert len(a["ep"]) == len(b["ep"]) == 320
    table = {}
    for key in a.files:
        if key == "ep":
            continue
        role, name = key.split("__")
        assert key in b
        table.setdefault(role, {})[name] = a[key] + b[key]
    judge(
        table,
        [("revise", "post"), ("revise", "prior"), ("post", "prior")],
        "pooled_games",
        np.stack([a["ep"], b["ep"]], 1),
    )


if __name__ == "__main__":
    main()
