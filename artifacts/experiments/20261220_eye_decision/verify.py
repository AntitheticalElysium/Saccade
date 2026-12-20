"""Check snapshots, per-site paired estimates and held-out scores with original labels."""

from fit import ROOT, OLD, SEEDS, torch, np, json, windows, LookHead
import hashlib


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    worst = 0.0
    seen = 0
    summary = {}
    for arm in ("current", "history", "full"):
        x = windows("dev", arm)
        for seed in SEEDS:
            base = ROOT / f"run/{arm}{seed}"
            a = torch.load(base.with_suffix(".pt"), map_location="cpu", weights_only=True)
            k = LookHead(512)
            k.load_state_dict(a["head"])
            saved = np.load(base.with_suffix(".npz"))[arm]
            assert np.isfinite(saved).all()
            for j in range(0, len(saved), 64):
                z = k((x[j : j + 64].float() - a["mean"]) / a["std"]).numpy()
                assert np.array_equal(z, saved[j : j + 64])
            seen += saved.shape[0] * saved.shape[1]
            summary[arm + str(seed)] = hashlib.sha256(base.with_suffix(".pt").read_bytes()).hexdigest()
    cnt = 0
    for name in ("refits", "positions", "motor"):
        r = json.loads((ROOT / f"{name}.json").read_text())
        f = np.load(ROOT / f"{name}.npz")
        arrays = {k: f[k] for k in f.files}
        for j, key in enumerate(f["pairs"]):
            for k, y in r[key].items():
                use = arrays[k + "_mask"]
                assert use.sum() == y["sites"]
                assert len(set(arrays["episode"][use])) == y["games"]
                diff = abs(arrays[k][use, j].astype(float).mean() - y["delta"][0])
                assert diff < 1.0e-7
                worst = max(worst, diff)
                cnt += 1
    tab = json.loads((ROOT / "training.json").read_text())
    assert len(tab) == 9 and all(x["updates"] == 2592 and x["n"] == 8176 for x in tab)
    rows = np.load(OLD / "sites_dev.npz")["rows"]
    assert rows.shape == (4579, 10)
    assert np.unique(rows[:, :2], axis=0).shape[0] == len(rows)
    result = dict(logit_pairs_reloaded=seen, estimates=cnt, worst_error=worst, head_sha256=summary)
    (ROOT / "verified.json").write_text(json.dumps(result, indent=1) + "\n")
    print(seen, cnt, worst)


if __name__ == "__main__":
    check()
