"""Does the residual isolate actual world events once the camera moves? No fitted weights."""

from extra import get, ROOT, Path, np, json, estimates

DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"


def main():
    z = get()[1]
    test = z["world"] >= 216
    z = {k: v[test] for k, v in z.items()}
    a = []
    for g in range(9, 13):
        m = np.load(DATA / f"meta{g}.npz")
        take = z["world"] // 24 == g
        at = (z["world"][take, None] % 24, z["time"][take, None] + np.array([0, 1]))
        a.append({k: m[k][at] for k in ["pos", "packed", "sleeping", "light", "position"]})
    pos, packed, sleep, light, position = [np.concatenate([v[k] for v in a]) for k in a[0]]
    delta = np.diff(pos.astype(int), axis=1)[:, 0]
    move = np.any(delta != 0, 1)
    assert np.array_equal(move, z["motion"])
    dst = np.arange(63)
    y = dst // 9 + delta[:, 0, None]
    x = dst % 9 + delta[:, 1, None]
    src = (y * 9 + x).clip(0, 62)
    j = np.arange(len(move))[:, None]
    c0 = packed[j, 0, src]
    c1 = packed[:, 1]
    Y = pos[:, 1, 0, None] + dst // 9 - 3
    X = pos[:, 1, 1, None] + dst % 9 - 4
    ok = (
        (x >= 0)
        & (x < 9)
        & (y >= 0)
        & (y < 7)
        & (src != 31)
        & (dst != 31)
        & (X >= 0)
        & (Y >= 0)
        & (X < 64)
        & (Y < 64)
    )
    cal = np.load(ROOT.parent / "20261218_phase2/calibration.npz")
    offset = 63 + position[:, 0].astype(int) - position[:, 1].astype(int)
    matched = np.full_like(src, -1)
    matched[:, cal["dest"]] = cal["src"][offset[:, 0], offset[:, 1]]
    assert np.array_equal(matched[ok], src[ok])
    occ = (c0 >= 32).astype(int) + 2 * (c1 >= 32)
    stable = (c0 % 32) == (c1 % 32)
    neg = ok & stable & (occ == 0)
    groups = {
        "appear": ok & stable & (occ == 2),
        "vacate": ok & stable & (occ == 1),
        "terrain": ok & ~stable & (occ == 0),
    }
    vals = [z[k].astype(float).reshape(-1, 81, 16)[:, :63] for k in ("initial", "response", "forecast")]
    initial, actual, guess = vals
    diff = {
        k: np.mean((v - actual) ** 2, axis=2)
        for k, v in [("screen", initial), ("forecast", guess), ("aligned", initial[j, matched.clip(min=0)])]
    }
    res = {"checked_camera_matches": int(ok.sum())}
    raw = {"world": z["world"], "moving": move}
    for tag, posmask in groups.items():
        data = {}
        use = posmask.any(1) & neg.any(1)
        for name, signal in diff.items():
            score = np.full(len(move), np.nan)
            for i in np.flatnonzero(use):
                v = signal[i, posmask[i], None] - signal[i, neg[i]][None, :]
                score[i] = ((v > 0) + 0.5 * (v == 0)).mean()
            data[name] = score
        for ref in ["screen", "aligned"]:
            data["vs_" + ref] = data["forecast"] - data[ref]
        raw.update({tag + "_" + k: v for k, v in data.items()})
        for name, mask in [("moving", move), ("still", ~move)]:
            row = mask & use
            if not row.any():
                continue
            result = estimates(z["world"][row], {k: v[row] for k, v in data.items()})
            result["cells"] = int(posmask[row].sum())
            print(tag, name, row.sum(), [round(v[0], 4) for v in list(result.values())[3:6]])
            res[tag + "_" + name] = result
    for tag, mask in [("moving", move), ("still", ~move)]:
        sel = neg & mask[:, None]
        res["stable_" + tag] = {k: float(v[sel].mean()) for k, v in diff.items()}
        res["stable_" + tag].update(rows=int(mask.sum()), cells=int(sel.sum()))
    np.savez_compressed(ROOT / "motion.npz", **raw)
    (ROOT / "motion.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
