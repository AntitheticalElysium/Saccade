"""Contrast initial retrieval, motion-sensitive information, forecast scoring and true reward ranking separately."""

from .common import Data, G, OUT, Q, dump, measure, np
from .path_stats import load_parts
import sys


def compare(partial):
    z = load_parts("approach", None if partial else 20)
    a = np.load(OUT / "engine.npz")
    take = z["ix"]
    specs = a["choices"][take]
    ep, t = specs[:, :2].astype(int).T
    dest = specs[:, 4:8].astype(bool)
    assert dest.any(1).all() and len(set(ep)) == len(ep)
    data = Data()
    cells = np.array([30, 32, 22, 40])
    labels = data.l["s_view"][data.starts[ep] + t].reshape(len(ep), 63)
    target = labels[:, cells]
    initial = data.l["s_pos"][data.starts[ep] + t].astype(int)
    alive = (a["delta"][take, 1:5] != 0).any(-1)
    occupied = np.zeros_like(dest)
    for k in G.KINDS:
        ix = data.starts[ep] + t
        positions = data.l["s_" + k + "_p"][ix]
        mask = data.l["s_" + k + "_m"][ix]
        occupied |= (
            mask[:, None, :]
            & ((positions[:, None, :, :] == (initial[:, None] + Q.OFF[cells])[:, :, None]).all(-1))
        ).any(-1)
    truth = a["reward"][take, 1:].mean(1)
    informed = np.ptp(truth, axis=1) > 1e-6
    result = dict(
        games=len(ep),
        informative=int(informed.sum()),
        visible=measure(ep, z["real_ground"][:, cells] == target, dest & ~occupied),
        real_motion=measure(ep, (z["real_movement"] < 0.5) == alive, dest),
        different_directions=int((alive.any(1) & ~alive.all(1)).sum()),
    )
    slots = specs[:, 2].astype(int)
    rows = np.arange(len(ep))
    for mode in ("sample", "sensed"):

        def val(cond):
            k = mode + cond + "_"
            est = z[k + "expected"]
            win = est.argmax(-1)
            regret = truth.max(1) - truth[rows, win]
            probs = 1 - z[k + "movement"]
            chosen = probs.argmax(1)
            return dict(
                landed=z[k + "landed"],
                survive=z[k + "alive"],
                ground=z[k + "ground"][:, cells] == target,
                mse=z[k + "err"][:, cells],
                hit=(probs > 0.5) == alive,
                square=(probs - alive) ** 2,
                choice=alive[rows, chosen],
                regret=regret,
                best=regret < 1e-6,
                rmse=((est - truth) ** 2).mean(1),
                rewarderr=abs(est[rows, slots] - truth[rows, slots]),
                winner=win,
            )

        full, empty = val(""), val("_empty")
        q = {}
        agree = full["landed"] & empty["landed"]
        valid = full["survive"] & empty["survive"]
        mixed = alive.any(1) & ~alive.all(1)
        for label, metric, cond in [
            ("pose", "landed", None),
            ("survival", "survive", None),
            ("ground", "ground", dest & ~occupied),
            ("ground_aligned", "ground", dest & ~occupied & agree[:, None]),
            ("periphery", "mse", dest),
            ("periphery_other", "mse", ~dest),
            ("move_accuracy", "hit", dest),
            ("move_accuracy_aligned", "hit", dest & agree[:, None]),
            ("move_accuracy_occupied", "hit", dest & occupied),
            ("move_brier", "square", dest),
            ("move_brier_other", "square", ~dest),
            ("open", "hit", dest & alive),
            ("blocked", "hit", dest & ~alive),
            ("choose_open", "choice", mixed),
            ("action_mse", "rmse", informed),
            ("choose_best", "best", informed),
            ("regret", "regret", informed),
            ("regret_live", "regret", informed & valid),
            ("regret_aligned", "regret", informed & agree),
            ("factual", "rewarderr", None),
        ]:
            q[label] = measure(ep, full[metric], cond, empty[metric])
        q["choice_changes"] = measure(ep, full["winner"] != empty["winner"], informed)
        q["rescued"] = int(((full["best"] & ~empty["best"]) & informed).sum())
        q["spoiled"] = int(((~full["best"] & empty["best"]) & informed).sum())
        # Can the eye-independent motor probe distinguish opposing possibilities at once?
        q["random_regret"] = measure(ep, truth.max(1) - truth.mean(1), informed)
        result[mode] = q
        print(
            mode,
            len(ep),
            [
                (k, round(v["mean"], 3), round(v["reference"], 3))
                for k, v in q.items()
                if k in ("choose_open", "move_accuracy", "regret", "choose_best", "ground", "pose") and v
            ],
            flush=True,
        )
    if not partial:
        dump("approach", result)


if __name__ == "__main__":
    compare("--partial" in sys.argv)
