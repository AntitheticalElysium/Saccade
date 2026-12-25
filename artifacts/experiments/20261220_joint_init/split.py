"""Descriptive sensitivity to world, life and history composition after the live comparison. No fitted model."""

from report import ROOT, RUN, A, load, totals, roll, ci, json, np
import sys

sys.path.insert(0, str(ROOT.parent / "20261218_phase2"))
import layout

layout.RUN = RUN


def slices():
    fields = []
    for world in range(576, 672):
        z = layout.lane(world // 24, world % 24)
        d, k = layout.inventory(z)
        cross = (
            z["life"][:, None]
            != z["life"][(np.arange(len(d["gap"]))[:, None] - d["gap"]).clip(0, len(d["gap"]) - 1)]
        )
        r = (d["gap"] > 8) & d["archived"] & z["anchor"][:, None]
        m = r & k["witness"]
        fields.append(
            {
                name: y[:512]
                for name, y in dict(
                    all=r,
                    prior_life=r & cross,
                    within=r & ~cross,
                    clear=r & k["stable"],
                    witness=m,
                    changed_across=m & cross,
                    changed_within=m & ~cross,
                    after256=r & (d["gap"] > 256),
                    changed_shifted=m & k["shifted"],
                    changed_same=m & k["same"],
                    single=m & k["once"],
                    occluded=r & k["occluded"],
                    not_sleeping=r & ~z["sleeping"][:, None],
                    changed_awake=m & ~z["sleeping"][:, None],
                    changed_sleep=m & z["sleeping"][:, None],
                    sleeping=r & z["sleeping"][:, None],
                    fresh=m & (d["amount"] < 25),
                    dense=m & (d["amount"] >= 25),
                ).items()
            }
        )
    return {k: np.stack([v[k] for v in fields]) for k in fields[0]}


def main():
    split = slices()
    data = {}
    for arm in A:
        z = load(arm)
        assert np.array_equal(z["returns"], split["all"])
        assert np.array_equal(z["changes"], split["witness"])
        data[arm] = {}
        for k, mask in split.items():
            if not mask.any():
                continue
            data[arm][k] = totals(z["coarse"], mask)
            sel = np.arange(512) % 128 >= 96
            for j, tag in enumerate(["on", "drop", "rotate"]):
                if mask[:, sel].any():
                    data[arm][k + "_" + tag] = totals(z["physical"][:, :, j], mask[:, sel])
        del z

    def compare(a, b):
        keep = a[:, 1] > 0
        s = (a.sum(0) - a)[:, 0]
        t = (b.sum(0) - b)[:, 0]
        leave = 100 * (s[t > 0] / t[t > 0] - 1.0)
        return dict(
            n=int(a[:, 1].sum()),
            worlds=int(keep.sum()),
            worse=int((a[:, 0] > b[:, 0]).sum()),
            change=ci(100 * (roll(a) / roll(b) - 1)),
            leave_range=np.quantile(leave, [0.0, 1.0]).tolist() if len(leave) else None,
        )

    v = data["copy"]
    out = {name: {k: compare(v[k], data[name][k]) for k in split if k in v} for name in A[1:]}
    for m in ["drop", "rotate"]:
        out[m] = {k: compare(v[k + "_on"], v[k + "_" + m]) for k in split if k + "_on" in v}
    pack = {arm + "_" + k: v for arm, x in data.items() for k, v in x.items()}
    np.savez_compressed(ROOT / "split.npz", **pack)
    (ROOT / "split.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for tag in [
        "all",
        "prior_life",
        "within",
        "clear",
        "witness",
        "changed_within",
        "changed_across",
        "changed_awake",
        "changed_sleep",
        "changed_shifted",
        "single",
        "dense",
    ]:
        if tag in out["absent"]:
            print(tag, out["absent"][tag], flush=True)


if __name__ == "__main__":
    main()
