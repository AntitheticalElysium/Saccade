"""Post hoc availability check. Exact state labels for scoring. Simple nearest sensory example from fit worlds.
Do not give the learner a counter location, previous trial, source or yield."""

from opportunity import C, D, N, L, ROOT, OUT, gather, jax, np, json
from scipy.spatial import cKDTree


def label_batch(g):
    z = dict(np.load(D.DATA / f"meta{g}.npz"))
    rules = json.loads((D.DATA / f"batch{g}.json").read_text())["rules"]
    par = L.stack(rules)
    key = jax.random.PRNGKey(21826010 + g)
    _, initial = jax.vmap(C.env.reset)(jax.random.split(jax.random.fold_in(key, 0), N), par)
    keys = jax.vmap(lambda a: jax.random.split(jax.random.split(a, 4)[3], N))(
        jax.random.split(jax.random.fold_in(key, 1), 5000)
    )
    mask = z["valid"] & ~z["done"] & ~z["final"]
    acts = z["act"][mask].reshape(N, 5000).T
    time = np.where(mask)[1].reshape(N, 5000)
    s = initial
    rows = []
    for i in range(0, 5000, 100):
        s, (_, info) = gather(s, initial, par, keys[i : i + 100], acts[i : i + 100])
        rows.append(
            {
                k: np.asarray(info[k])
                for k in ["raw", "food", "pos", "d", "f", "drink", "cow", "plant", "dead", "face"]
            }
        )
    data = {k: np.concatenate([r[k] for r in rows]).swapaxes(0, 1) for k in rows[0]}
    assert np.array_equal(z["pos"][mask].reshape(N, 5000, 2), data["pos"])
    return dict(**data, time=time)


def main():
    info = json.loads((ROOT / "laws.json").read_text())
    periphery = {}
    fix = {}
    labels = {}
    for g in [0, 1, 2, 3, 9, 10, 11, 12]:
        file = OUT / f"logged{g}.npz"
        if not file.exists():
            np.savez_compressed(file, **label_batch(g))
        labels[g] = dict(np.load(file))
        periphery[g] = np.load(D.DATA / f"{g}_p.npy", mmap_mode="r")
        fix[g] = np.load(D.DATA / f"{g}_fix.npy", mmap_mode="r")
        print(g, flush=True)
    rr = []
    for code, slot, field, delta in [("drink", 65, "raw", "d"), ("food", 64, "food", "f")]:
        # Every fifth pre-action reading in the training set. Reuse identical calibration on all fresh worlds.
        samples = []
        digits = []
        for g in range(4):
            tt = labels[g]["time"][:, ::5]
            samples.append(periphery[g][np.arange(N)[:, None], tt, slot].reshape(-1, 16))
            digits.append(labels[g][field][:, ::5].ravel())
        index = cKDTree(np.concatenate(samples).astype(float))
        digit = np.concatenate(digits)
        for g in [9, 10, 11, 12]:
            for ev in info["batches"][str(g)]["strict"]:
                if (ev["tag"] == "drink") != (code == "drink"):
                    continue
                lane_index = ev["world"] % N
                times = []
                expected = []
                for action in [ev["source"], ev["action_index"]]:
                    t = labels[g]["time"][lane_index, action]
                    times.extend([t, t + 1])
                    v = int(labels[g][field][lane_index, action])
                    expected.extend([v, v + int(labels[g][delta][lane_index, action])])
                obs = periphery[g][lane_index, times, slot].astype(float)
                seen = (np.abs(fix[g][lane_index, times].astype(int) - np.array([7, slot - 63])) <= 1).all(1)
                decoded = digit[index.query(obs)[1]]
                right = decoded == np.array(expected)
                rr.append(
                    dict(
                        kind=ev["tag"],
                        source_both=bool(right[:2].all()),
                        target_both=bool(right[2:].all()),
                        all_four=bool(right.all()),
                        source_gazed=bool(seen[:2].any()),
                        target_gazed=bool(seen[2:].any()),
                        source_post=bool(seen[1]),
                        target_post=bool(seen[3]),
                    )
                )
    out = {}
    for kind in ["drink", "plant", "cow", "all"]:
        rows = [r for r in rr if kind == "all" or kind == r["kind"]]
        out[kind] = dict(
            n=len(rows), **{key: int(sum(r[key] for r in rows)) for key in rr[0] if key != "kind"}
        )
    print(out)
    (ROOT / "hud.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
