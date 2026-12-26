"""Is the bright/dim separation expressed along the camera's ordinary light-code axis?
Post hoc readout in reported code units. No regression or fitting to model outputs.
"""

from paired import np, D, bootstrap, ci, dump


def test(name):
    f = np.load(D / f"illumination_{name}.npz")
    q = f["target"]
    y = f["truth"].astype(float)
    b = q >= 0.5
    lo = y[~b].mean(0)
    axis = y[b].mean(0) - lo
    direction = axis / (axis @ axis)
    u = bootstrap(b.sum()) / b.sum()
    v = bootstrap((~b).sum()) / (~b).sum()

    def gap(a):
        return u @ a[b] - v @ a[~b]

    base = gap((y - lo) @ direction)
    out = {}
    for key in ("truth", "prior", "on", "off", "early"):
        t = f[key].astype(float)
        if t.ndim == 3:
            t = t.mean(1)
        w = (t - lo) @ direction
        contrast = gap(w)
        out[key] = dict(
            mean_if_bright=float(w[b].mean()),
            mean_if_dim=float(w[~b].mean()),
            separation=ci(contrast),
            fraction=ci(contrast / base),
            per_world=w,
            correlation=None if np.ptp(w) < 1e-9 else np.corrcoef(w, q)[0, 1],
        )
        print(name, key, np.round([w[b].mean(), w[~b].mean()], 4), np.round(ci(contrast / base), 4))
    return out


if __name__ == "__main__":
    dump("light_axis", {k: test(k) for k in ("old", "new")})
