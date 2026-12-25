"""Rebuild the six-policy return totals from the raw simulator steps, including the terminal transition."""

from .core import np, RUN, cat, load, write, log
from .live import ROLES


def run():
    raw = cat([dict(np.load(f)) for f in sorted(RUN.glob("live_????.npz"))])
    d = load("lives")
    keys = np.random.default_rng(192047).permutation(1009)[:320]
    np.testing.assert_array_equal(keys, d["ep"])
    np.testing.assert_array_equal(keys, raw["ep"])
    assert raw["cmd"].shape == (320, len(ROLES), 256)
    for k in ("cmd", "fix", "r", "end", "ach"):
        assert (raw[k][:, :, 0] == raw[k][:, 0:1, 0]).all()
    assert np.isfinite(raw["r"]).all() and np.isin(raw["cmd"], np.arange(17)).all()
    assert np.isin(raw["fix"], np.arange(1, 8)).all()
    out = {}
    for i, k in enumerate(ROLES):
        rewards = raw["r"][:, i].astype(float)
        death = raw["end"][:, i].astype(bool)
        stop = np.array([np.flatnonzero(m)[0] + 1 if m.any() else 256 for m in death])
        for horizon in (32, 64, 128, 256):
            test = np.array([v[: min(horizon, end)].sum() for v, end in zip(rewards, stop)])
            np.testing.assert_allclose(test, d[f"{k}_return{horizon}"], atol=3.0e-6, rtol=3.0e-6)
        np.testing.assert_array_equal(stop, d[k + "_steps"])
        np.testing.assert_array_equal(~death.any(1), d[k + "_survival"])
        ach = raw["ach"][:, i][np.arange(len(stop)), stop - 1]
        np.testing.assert_array_equal(ach.sum(1), d[k + "_achievements"])
        out[k] = {
            v: float(d[k + "_" + v].mean())
            for v in (
                "return32",
                "return64",
                "return128",
                "return256",
                "survival",
                "steps",
                "achievements",
                "hud",
                "repeat",
            )
        }
        out[k]["reached"] = ach.sum(0)
        log(k, out[k]["return256"], out[k]["steps"], out[k]["survival"])
    write("play_checks", out)


if __name__ == "__main__":
    run()
