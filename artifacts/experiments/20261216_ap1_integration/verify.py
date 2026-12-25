"""Independent arithmetic from per-game data and small reusable paired records."""

from .common import HERE, OUT, W, OLD, read, dump, np
from .path_stats import load_parts, same, through
import hashlib


def main():
    files = [
        W / "ckpt_10.pt",
        W / "predictive_gaze.bin",
        W / "predictive_gaze.jsonl",
        W / "s1/results.samples.npz",
        OLD / "stochastic.npz",
    ]
    trace = read(HERE / "trace.json")
    checks = read(HERE / "qualification.json")
    ep = np.load(OUT / "engine.npz")
    hist = load_parts("history", 64)
    app = load_parts("approach", 20)
    group = load_parts("remove", 20)
    dream = load_parts("dream", 24)
    sim = np.load(OLD / "stochastic.npz")
    grade = load_parts("grade", 24)
    data = {}

    def put(tag, src, keys):
        for k in keys:
            data[tag + "_" + k] = src[k]

    for r in trace:
        assert sum(r["counts"]) == 2560000
    assert trace[-1]["published"] == 3521 and trace[-1]["candidate"] == 6021
    assert [x["i"] for x in trace if not x["failed"]] == [2, 4, 5, 6]
    np.testing.assert_array_equal(group["ix"], app["ix"])
    assert len(set(app["ix"])) == 160
    avail = (ep["delta"][app["ix"], 1:5] != 0).any(2)
    mixed = avail.any(1) & ~avail.all(1)
    row = np.arange(len(mixed))
    choices = [
        int((avail[row, group[tag + "_movement"].argmin(1)] & mixed).sum())
        for tag in ("unchanged", "destination", "control")
    ]
    assert mixed.sum() == 102 and choices == [87, 78, 87]
    val = ep["reward"][:, 1:].mean(1)
    informed = np.ptp(val, axis=1) > 1e-6
    assert informed.sum() == 138
    top = [
        int(
            (
                (val[np.arange(256), hist[k][hist["ix"].argsort()].argmax(1)] >= val.max(1) - 1e-6) & informed
            ).sum()
        )
        for k in ("uu", "eu", "ue", "ee")
    ]
    assert top == [107, 110, 112, 115]
    for metric in ["visual", "reward", "nonzero", "continued", "termination", "joint"]:
        key = {
            "visual": "visual",
            "nonzero": "reward",
            "continued": "cont",
            "termination": "cont",
            "reward": "reward",
            "joint": "joint",
        }[metric]
        death = grade["death"].astype(bool)
        mask = dict(
            visual=~grade["end"].astype(bool),
            reward=~death & (grade["reward"] == 0),
            nonzero=~death & (grade["reward"] != 0),
            continued=~death,
            termination=death,
            joint=np.ones_like(death),
        )[metric]
        for comp, row in checks.items():
            x, y = comp.split("_")

            def values(tag):
                return (
                    (
                        grade[tag + "_reward"] + grade[tag + "_cont"]
                        if key == "joint"
                        else grade[tag + "_" + key]
                    )
                    .astype(float)
                    .mean(1)
                )

            assert mask.sum() == row[metric]["n"]
            np.testing.assert_allclose((values(x) - values(y))[mask].mean(), row[metric]["mean"], atol=1e-7)
    assert (
        checks["published_uniform"]["visual"]["n"] == 128
        and checks["candidate_uniform"]["termination"]["n"] == 64
    )
    np.testing.assert_array_equal(sim["step"][:, 0], dream["target"])
    missed = (~same(dream["sample_step"], dream["target"]) & through(dream["sample_death"])).any(1)
    assert missed.sum() == 85
    put("engine", ep, ep.files)
    put("history", hist, hist.keys())
    put(
        "approach",
        app,
        [k for k in app if k.endswith(("_expected", "_landed", "_movement", "_alive")) or k == "ix"],
    )
    put(
        "specific",
        group,
        [k for k in group if k.endswith(("_expected", "_movement", "_energy")) or k in ("on", "off", "ix")],
    )
    put(
        "dream",
        dream,
        [
            k
            for k in dream
            if k.endswith(("_step", "_death", "_real", "_mean"))
            or k in ("ids", "offset", "action", "target", "r")
        ],
    )
    put("grade", grade, grade.keys())
    decision = np.load(OUT / "decision.npz")
    put("look", decision, ["time", "ep", "r", "d", "actual", "expected"])
    data["look_probability"] = decision["prob"][:, [5, 9]]
    np.savez_compressed(HERE / "paired.npz", **data)

    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    hashes = {str(x.parent.name + "/" + x.name): digest(x) for x in files}
    dump(
        "verified",
        dict(
            inputs_sha256=hashes,
            grade_roots=len(grade["ep"]),
            training_sites=len(np.load(OUT / "sites.npz")["table"]),
            live_misses=int(missed.sum()),
            open_full_target_control=choices,
            optimal_uu_eu_ue_ee=top,
        ),
    )
    print("Verified qualification means, training counts, simulator targets, forecast choices and movement.")


if __name__ == "__main__":
    main()
