"""Remove target reads or the same number of reads elsewhere. Score against the exact game."""

from .common import Data, OUT, measure, dump, np, G, Q
from .path_stats import load_parts


def main():
    z = load_parts("remove", 20)
    original = load_parts("approach", 20)
    for what in ["expected", "movement", "err"]:
        np.testing.assert_array_equal(z["unchanged_" + what], original["sensed_" + what])
    np.testing.assert_array_equal(z["ix"], original["ix"])
    a = np.load(OUT / "engine.npz")
    take = z["ix"]
    spec = a["choices"][take]
    ep, t = spec[:, :2].astype(int).T
    assert len(set(ep)) == len(ep)
    dest = spec[:, 4:8].astype(bool)
    cells = np.array([30, 32, 22, 40])
    alive = (a["delta"][take, 1:5] != 0).any(-1)
    truth = a["reward"][take, 1:].mean(1)
    informative = np.ptp(truth, axis=1) > 1e-6
    mixed = alive.any(1) & ~alive.all(1)
    rows = np.arange(len(ep))
    data = Data()
    ix = data.starts[ep] + t
    initial = data.l["s_pos"][ix].astype(int)
    occupied = np.zeros_like(dest)
    for k in G.KINDS:
        positions = data.l["s_" + k + "_p"][ix]
        mask = data.l["s_" + k + "_m"][ix]
        occupied |= (
            mask[:, None, :]
            & ((positions[:, None, :, :] == (initial[:, None] + Q.OFF[cells])[:, :, None]).all(-1))
        ).any(-1)

    def val(tag):
        est = z[tag + "_expected"]
        probs = 1 - z[tag + "_movement"]
        regret = truth.max(1) - truth[rows, est.argmax(1)]
        return dict(
            regret=regret,
            best=regret < 1e-6,
            choose_open=alive[rows, probs.argmax(1)],
            move_accuracy=(probs > 0.5) == alive,
            move_brier=(probs - alive) ** 2,
            mse=z[tag + "_err"][:, cells],
            strength=z[tag + "_energy"].sum(1),
        )

    assert np.array_equal(z["on"].sum(-1), z["off"].sum(-1))
    assert not (z["on"] & z["off"]).any()
    result = dict(
        pairs=z["on"].sum(),
        per_step=z["on"].sum((0, 2)),
        target_energy=np.sum(z["destination_energy"]),
        control_energy=np.sum(z["control_energy"]),
    )
    for left, right in [("unchanged", "destination"), ("unchanged", "control"), ("control", "destination")]:
        x, y = val(left), val(right)
        stats = {}
        for name, key, mask in [
            ("regret", "regret", informative),
            ("choose_best", "best", informative),
            ("choose_open", "choose_open", mixed),
            ("move_accuracy", "move_accuracy", dest),
            ("move_accuracy_clear", "move_accuracy", dest & ~occupied),
            ("move_accuracy_other", "move_accuracy", ~dest),
            ("move_brier", "move_brier", dest),
            ("periphery", "mse", dest),
            ("other", "mse", ~dest),
            ("energy", "strength", None),
        ]:
            stats[name] = measure(ep, x[key], mask, y[key])
        result[left + "_vs_" + right] = stats
        print(
            left,
            right,
            [(k, round(v["difference"], 4), np.round(v["ci95"], 4)) for k, v in stats.items()][:4],
        )
    dump("specificity", result)


if __name__ == "__main__":
    main()
