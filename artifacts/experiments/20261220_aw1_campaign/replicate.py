"""Independent reset keys and a calibration diagnostic. Do not change the primary experiment."""

import evaluate as E
from analysis import trajectories, gather, judge
from net import torch, DEV, np, setup, save
import json, gc


def main():
    setup()
    m, body, eye, k = E.load("motors", DEV)
    assert k == 625
    eps, info = E.worlds(m)
    base = E.order
    E.order = lambda eps: np.random.default_rng(17026).permutation(len(eps))[320:640]
    assert not set(E.order(eps)) & set(base(eps))
    scores = {}
    for role in ("post", "prior", "revise"):
        E.interact("second", m, body, eye, eps, k, role)
        data = gather("games_second_" + role)
        assert np.array_equal(data["rows"], E.order(eps))
        scores[role] = trajectories(data)
        gc.collect()
    judge(scores, [("post", "prior"), ("revise", "prior"), ("revise", "post")], "second_games", E.order(eps))
    E.order = base

    # Temperature fixed from the monitoring panel, with precisely the original rollout seeds.
    class Calibrated(E.Actor):
        def decision(self, *args, **kwargs):
            return super().decision(*args, **kwargs) / 0.8442937782971043

    E.Actor = Calibrated
    E.interact("monitor_temp", m, body, eye, eps, k, "revise")
    d = gather("games_monitor_temp_revise")
    assert np.array_equal(d["rows"], base(eps))
    judge(
        {"calibrated": trajectories(d), "native": trajectories(gather("games_motors_revise"))},
        [("calibrated", "native")],
        "temperature_games",
        base(eps),
    )


if __name__ == "__main__":
    main()
