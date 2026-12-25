"""Double-precision normal equation refit, without using carried P, W or saved treatment deltas."""

from .common import np, info, npz, save, report, cohort, AM, space, RUN
from .capture import restore, state, tape
from .separate import parameters, trace
import time
from scipy.linalg import solve


def one(s, h, z, j, grid, w0, lam):
    t, c, threshold = int(z["t"][j]), int(z["slot"][j]), int(z["boundary"][j])
    tag = trace(grid, t, c)
    n = t - 4
    donor = s["route"]
    ix = np.flatnonzero(donor["dst"].numpy() == c) if donor else []
    if not len(ix):
        return np.zeros(5)
    when = t - np.rint(np.exp(donor["feat"].numpy()[ix, 1])).astype(int)
    where = donor["src"].numpy()[ix]
    p = grid["pos"][:n]
    kw = h["k"][:n].numpy().astype(float)
    w = h["w"][:n].numpy().astype(float)
    values = h["v"][:n].numpy().reshape(n, 4, 82, 16)
    same = (p[:, None] == p[when][None]).all(2)
    assert (np.where(same, np.arange(n)[:, None], -1).max(0) == when).all()
    seen = same & tag["clean"][:n, None]
    past = np.arange(n) < threshold
    new = seen & ~past[:, None]
    old = seen & past[:, None]
    truth = (where == tag["sources"][when]) & tag["visible"][when]
    gone = truth & old.any(0) & ~(same & ~past[:, None]).any(0)
    revise = truth & old.any(0) & new.any(0)
    assert gone.sum() == z["n_A"][j] and revise.sum() == z["n_B"][j]
    c0 = donor["alpha"].numpy()[ix].astype(float)
    c0 /= c0.sum()
    c1 = c0.copy()
    if (new.any(0) & truth).any():
        c1[gone] = 0
        c1 /= c1.sum()
    oracle = []
    for b in range(4):
        phi = kw[:, b]
        precision = (phi.T * w[:, b]) @ phi + np.eye(phi.shape[1]) * lam
        # Solve afresh for the left multipliers at every donor's own key.
        coefficient = (phi @ solve(precision, phi[when].T, assume_a="pos")) * w[:, b, None]
        projected = solve(precision, phi[when].T, assume_a="pos")
        prior = np.einsum("kcd,dk->kc", w0[b, where], projected) * lam
        factual = prior.copy()
        changed = prior.copy()
        for u, slot in enumerate(where):
            v = values[:, b, slot].astype(float)
            factual[u] += coefficient[:, u] @ v
            if revise[u]:
                v[same[:, u] & past] = np.average(v[new[:, u]], axis=0, weights=w[new[:, u], b])
            changed[u] += coefficient[:, u] @ v
        oracle.append([c0 @ factual, c1 @ factual, c0 @ changed, c1 @ changed])
    base = np.stack([z[k][j] for k in ["F", "A", "B", "AB"]])
    reconstructed = np.stack(oracle, 1)
    edits = (reconstructed - reconstructed[:1]) - (base - base[:1])
    return np.r_[np.abs(base - reconstructed).max((1, 2)), np.abs(edits).max()]


def main():
    grids = AM.G.episode_grids(cohort())
    w, lam, _ = parameters()
    groups = sorted(set(npz("panel")["rows"][:, 5]), reverse=True)
    tic = time.monotonic()
    out = []
    for g in groups:
        file = f"patch_{g:02d}"
        while not (RUN / (file + ".npz")).exists():
            time.sleep(9)
        z = npz(file)
        space()
        tag = f"refit_{g:02d}"
        if not (RUN / (tag + ".npz")).exists():
            x = []
            for j, e in enumerate(z["episode"]):
                if z["ctrl"][j]:
                    continue
                x.append(one(restore(state(z["i"][j])), restore(tape(e)), z, j, grids[e], w, lam))
            save(tag, j=z["j"][z["ctrl"] == 0], error=np.stack(x))
        a = npz(tag)["error"]
        assert np.isfinite(a).all()
        out.append(a)
        info(g, len(a), a.max(0).round(6), round(time.monotonic() - tic, 1))
    v = np.concatenate(out)
    assert len(v) == 566
    report(
        "refit",
        dict(
            total=len(v),
            columns=["F", "A", "B", "AB", "relative_to_F"],
            median_peak=np.median(v, 0),
            max_peak=v.max(0),
        ),
    )


if __name__ == "__main__":
    main()
