"""Interval and optimization arithmetic. Includes power zero and a no-correction control."""

import sys, numpy as np
import risk_fit as f


def run():
    gen = np.random.default_rng(12)
    d = gen.uniform(-12, -4, (3, 12, 60))
    b = np.arange(36).reshape(3, 12, 1) * 60
    s = gen.integers(0, 21, (3, 12, 45))
    t = gen.integers(24, 60, s.shape)
    z = f.Intervals(dict(risk=d, l=s + b, r=t + b, e=gen.uniform(0, 1.0, s.shape)), slice(None))
    report = {}
    for a, m in [
        ([0.1, 1.2, 0.3, -0.1], "length_power"),
        ([0.1, 1.3, 0.3], "pool"),
        ([0.1, 1.2], "exponent"),
        ([0.1, -0.05], "length_only"),
    ]:
        report[m] = f.check_grad(
            lambda x: z.objective(x, m)[0], lambda x: z.objective(x, m)[1], np.asarray(a), epsilon=1e-6
        )
        assert report[m] < 1e-4, report
    x = 0
    for r in (1.0, 0.5, 0.0):
        pred = z.pool(r)[0].reshape(*s.shape)
        for i, j, k in np.ndindex(s.shape):
            segment = d[i, j, s[i, j, k] + 1 : t[i, j, k] + 1]
            expected = np.log(np.mean(np.exp(r * segment))) / r if r else segment.mean()
            x = max(x, abs(expected - pred[i, j, k]))
    assert x < 1e-8
    report["largest_log_discrepancy"] = float(x)
    expected = np.exp(d).cumsum(-1).flatten()
    var = z.full([], "raw")[1]
    report["identity"] = float(np.abs(var - (expected[z.until] - expected[z.from_] + 0.0001)).max())
    assert report["identity"] < 1e-9
    print(report)
    f.write("risk_derivatives", report)


if __name__ == "__main__":
    run()
