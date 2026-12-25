"""DEV start at observation 31, after a complete 32-frame factual prefix. Never condition inclusion on future survival."""

from pilot import CK, D, RUN, SEED, save, np
from saccade.eval import s1 as S


def rows():
    data = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    eps = S.episodes(data)
    rng = np.random.default_rng(SEED + 515)
    random = rng.permutation(np.flatnonzero(data["ep_eps"] == 1.0))[:256]
    natural = rng.permutation(np.flatnonzero(data["ep_eps"] <= 0.25))[:128]
    ix = np.r_[random, natural]
    assert len(set(ix)) == 384
    gaze = np.load(CK.parent / "s1/results.samples.npz")["gaze_history"]
    offsets = D.frame_offsets(eps)
    starts = offsets[:-1] - np.arange(len(eps))
    z = {}
    for j, i in enumerate(ix):
        m = min(eps[i].T + 1, 64)
        assert m >= 33
        commands = slice(starts[i] + 31, starts[i] + m - 1)
        if j < 256:
            assert data["t_exogenous"][commands].all()
        r = [(int(i), j + 1, t, *gaze[offsets[i] + t]) for t in range(m)]
        clip = D.gather(eps, [r], sensor="artifacts/eda/s0")
        assert np.array_equal(clip["action"][0, 31 : m - 1], data["t_action"][commands])
        if m < 64:
            assert clip["terminated"][0, -1]
        for k, a in clip.items():
            if k == "target":
                continue
            if k not in z:
                z[k] = np.zeros((len(ix), 64, *a.shape[2:]), a.dtype)
            z[k][j, :m] = a[0]
            z[k][j, m:] = a[0, -1]
        z["action"][j, m - 1 :] = rng.integers(17, size=65 - m)
        z["prev_action"][j, 1:] = z["action"][j, :-1]
        z["reward"][j, m:] = 0
        z["valid"][j, m:] = False
    assert z["first"][:, 0].all() and not z["first"][:, 1:].any()
    z["ids"] = ix
    z["exogenous"] = np.arange(len(ix)) < len(random)
    np.savez(RUN / "panel.npz", **z)
    save(
        "panel.json",
        dict(
            index=ix.tolist(),
            eligible=len(ix),
            random=len(random),
            terminal=[int(b[:, -1].sum()) for b in np.split(z["terminated"], [256])],
        ),
    )
    print(len(ix), z["terminated"][:256, -1].sum(), z["terminated"][256:, -1].sum())


if __name__ == "__main__":
    rows()
