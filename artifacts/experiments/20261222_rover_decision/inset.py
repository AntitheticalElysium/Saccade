from drive import *

gain = json.load(open("drive.json"))["calibration"]
out = {}
data = {}
for k in TEST:
    m = scene.build(k)[0]
    fixes = np.random.default_rng(k + 6789).normal(0, 0.1, (20, 2))
    out[k] = {}
    for arm in ["wheels", "calibrated", "heading", "periodic"]:
        v, path, cmd, _ = mission(
            m,
            "heading" if arm == "periodic" else arm,
            gain if arm == "calibrated" else 1.0,
            stop=0.20,
            fixes=fixes if arm == "periodic" else None,
        )
        data[f"{k}_{arm}"] = path
        out[k][arm] = v
    if k % 12 == 0:
        print(k, flush=True)
summary = {}
for arm in out[1000]:
    a = [v[arm] for v in out.values()]
    summary[arm] = dict(
        success=sum(len(r["real"]) == 2 for r in a),
        atpad=sum(len(r["real"]) > 0 for r in a),
        declared=sum(r["done"] for r in a),
        home_m=float(np.median([r["home_m"] for r in a])),
    )
np.savez_compressed("inset.npz", **data)
Path("inset.json").write_text(json.dumps(dict(summary=summary, rows=out), indent=1) + "\n")
print(summary)
