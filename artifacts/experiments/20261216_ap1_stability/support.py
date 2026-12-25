"""External check on the independent previous 17-command panel with true histories.
These states are selected for returning terrain and enriched for nonzero reward."""

from .base import C, A, np, measure, write


def main():
    d = C.Data()
    p = np.load(C.OUT / "engine.npz")
    truth = p["reward"][:, 1:].mean(1)
    ep, t, acts = p["choices"][:, :3].astype(int).T
    hist = A.load_parts("history", 64)
    order = np.argsort(hist["ix"])
    rows = np.arange(len(ep))
    info = {}
    for k, tag in [("ee", "published"), ("uu", "uniform")]:
        z = hist[k][order]
        report = {}
        for group, portion in [
            ("all", np.ones(len(ep), bool)),
            ("recorded_nonzero_cohort", rows < 128),
            ("unconditioned_cohort", rows >= 128),
        ]:
            m = np.arange(17)[None] != acts[:, None]
            ex = d.l["t_exogenous"][d.offset[ep] + t].astype(bool)
            chosen = z.argmax(1)
            report[group] = dict(
                all_counterfactual=measure(ep, z, m & portion[:, None], truth),
                demonstrated=measure(ep, z[rows, acts], portion, truth[rows, acts]),
                do_observed=measure(ep, z[:, 5], (acts == 5) & portion, truth[:, 5]),
                do_counter=measure(ep, z[:, 5], (acts != 5) & portion, truth[:, 5]),
                do_counter_expert=measure(ep, z[:, 5], (acts != 5) & portion & ~ex, truth[:, 5]),
                do_counter_random=measure(ep, z[:, 5], (acts != 5) & portion & ex, truth[:, 5]),
                do_counter_from_direction=measure(
                    ep, z[:, 5], (acts >= 1) & (acts <= 4) & portion, truth[:, 5]
                ),
                picked=measure(ep, z[rows, chosen], portion, truth[rows, chosen]),
            )
        info[tag] = report
        print(
            tag,
            [
                (name, np.round([s["do_counter"]["difference"], *s["do_counter"]["ci95"]], 4))
                for name, s in report.items()
            ],
        )
    write("support", info)


if __name__ == "__main__":
    main()
