"""One matched-shape acuity check, preserving all original samples and scores."""

import evaluate as E
import full_choice
from analysis import gather, factual, judge, save
from net import RUN, ROOT, torch, np, setup, DEV
import gc, sys

old = E.current


def override(a, snap, z, windows, degraded=False, read=True):
    if not degraded:
        return old(a, snap, z, windows, degraded, read)
    # Exactly four positions for both the sharp forward and the corresponding blurred forward.
    assert windows.shape[1] == 1
    v = old(a, snap, z, windows.expand(-1, 4).clone(), True, read)
    for k, y in v.policy.items():
        v.policy[k] = y[:, :1]
    return v


def main(names):
    setup()
    E.current = override
    E.condition = full_choice.condition
    for name in names:
        m, bodies, eye, k = E.load(name, DEV)
        eps, info = E.worlds(m)
        E.histories("matched_" + name, m, bodies, eye, eps, info, k)
        v = gather("samples_matched_" + name)
        ref = gather("samples_" + name)
        for key in [
            "rows",
            "site_twin",
            "conf",
            "nll",
            "site_choices",
            "site_visual",
            "site_joint",
            "site_motor_revise",
        ]:
            np.testing.assert_array_equal(
                v[key][:, :4], ref[key][:, :4]
            ) if key == "site_motor_revise" else np.testing.assert_array_equal(v[key], ref[key])
        if "prior" in bodies:
            delta = float(v["site_delta_prior"][:, -1].max())
            assert delta < 1e-5, delta
        scores = {key: factual(v, key) for key in bodies}
        judge(scores, [], name + "_acuity", v["rows"])
        del m, bodies, eye
        gc.collect()


if __name__ == "__main__":
    main(sys.argv[1:])
