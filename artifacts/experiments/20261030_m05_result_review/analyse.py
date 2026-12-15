"""Independent, descriptive audit of saved M0.5 results. No training or recipe changes.

Reconstruct label-only context identities, verify provenance and summary arithmetic,
then examine paired outcomes, within-sample view agreement, and value strata.
Intervals cluster evaluation samples by episode; they do not cover training seeds.
"""
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "20261030_m05_guided_fovea"
E = importlib.import_module("artifacts.experiments.20261030_m05_guided_fovea.evaluate")
G = E.G


def main():
    r = json.loads((SRC / "eval/results.json").read_text())
    L = dict(np.load(ROOT / "artifacts/eda/s0/s0_dev_labels.npz"))
    rows, _ = E.rows_of(L, [{"p": range(int(t) + 1)} for t in L["ep_T"]], E.N)
    out = {"provenance": {}, "classes": {}, "summary_checks": 0}
    pins = {**r["provenance"]["sources_sha256"], **r["provenance"]["run"]["source_sha256"]}
    for label, c in r["checkpoints"].items():
        pins[c["path"]] = c["sha256"]
        pins[str((SRC / "eval" / f"{label}_readers.pt").relative_to(ROOT))] = c["readers_sha256"]
    for p, expected in pins.items():
        actual = hashlib.file_digest((ROOT / p).open("rb"), "sha256").hexdigest()
        out["provenance"][p] = actual == expected
    assert all(out["provenance"].values())

    def interval(x, m, ep):
        d = G.estimate(np.where(m, x, 0.0), m, ep)
        return {**d, "ci95": [d["est"] - 1.96*d["se"], d["est"] + 1.96*d["se"]]}

    for route in ("guided", "periphery"):
        for kind in rows:
            if kind == "move":
                continue
            zs = {label: dict(np.load(SRC / "eval" / f"{label}_{route}_{kind}.npz")) for label in r["checkpoints"]}
            a = zs["base"]
            ep = np.array([rows[kind][i][0] for i in a["row_ctx"]])
            for g, gm in E.groups(kind, a["start"]).items():
                dest = out["classes"].setdefault(f"{route}/{kind}/{g}", {})
                for label, z in zs.items():
                    assert np.array_equal(a["row_ctx"], z["row_ctx"])
                    assert np.array_equal(a["start"], z["start"])
                    m = gm & z["eligible"]
                    known = m & z["readable"]
                    main = "false_change" if kind.endswith("_fail") else "success"
                    assert np.array_equal(m, known | (m & z["unknown"]))
                    d = {"n_samples": int(m.sum()), "n_contexts": len(np.unique(z["row_ctx"][m])),
                         "n_episodes": len(np.unique(ep[m])), "outcome": interval(z[main], m, ep),
                         "unknown": float(z["unknown"][m].mean()), "recorded": float(z["recorded"][m].mean()),
                         "reading_histogram": {int(v): int(n) for v,n in zip(*np.unique(z["read"][known], return_counts=True))}}
                    if not kind.endswith("_fail"):
                        assert (z["success"][m].astype(int) + z["copy"][m] + z["other"][m] + z["unknown"][m] == 1).all()
                        for k in ("success", "copy", "other", "unknown"):
                            saved = r["checkpoints"][label]["prediction"][route][kind][g][k]
                            assert abs(float(z[k][m].mean()) - saved["est"]) < 1e-12
                            out["summary_checks"] += 1
                        d["counts"] = {k: int(z[k][m].sum()) for k in ("success", "copy", "other", "unknown")}
                    if route == "guided":
                        both = m & z["coherence_ok"]
                        d["same_sample_views"] = {
                            "both_readable": int(both.sum()), "disagree": int((both & ~z["coherent"]).sum()),
                            "both_correct_event": int((both & z["coherent"] & z["success"]).sum()),
                            "both_copy": int((both & z["coherent"] & z["copy"]).sum()),
                            "both_agree_wrong_value": int((both & z["coherent"] & z["other"]).sum()),
                        }
                        if kind == "table":
                            # Binary table readouts: agreement + glimpse reading uniquely identifies the periphery readout.
                            p_present = both & ((z["coherent"] & (z["read"] == 1)) | (~z["coherent"] & (z["read"] == 0)))
                            d["same_sample_views"].update(periphery_table=int(p_present.sum()),
                                periphery_only_table=int((p_present & (z["read"] == 0)).sum()),
                                glimpse_only_table=int((both & ~z["coherent"] & (z["read"] == 1)).sum()))
                    d["by_start_value"] = {}
                    for v in np.unique(z["start"][m]):
                        vm = m & (z["start"] == v)
                        d["by_start_value"][int(v)] = {"samples": int(vm.sum()), "outcome": float(z[main][vm].mean()),
                            "copy": float(z["copy"][vm].mean()), "unknown": float(z["unknown"][vm].mean()),
                            "down_one": float((z["readable"] & (z["read"] == z["start"]-1))[vm].mean())}
                    dest[label] = d
                for aa, bb in (("base", "guided_1500"), ("guided_0750", "guided_1500")):
                    az, bz = zs[aa], zs[bb]
                    m = gm & az["eligible"] & bz["eligible"]
                    main = "false_change" if kind.endswith("_fail") else "success"
                    gain = bz[main].astype(float)-az[main].astype(float)
                    d = {"difference": interval(gain, m, ep), "lost_success": int((m & az[main] & ~bz[main]).sum()),
                        "new_success": int((m & ~az[main] & bz[main]).sum()),
                        "unknown_only_difference_bounds": [float((gain - az["unknown"])[m].mean()),
                                                          float((gain + bz["unknown"])[m].mean())]}
                    successes_per_ep = {int(e): int(gain[m & (ep == e)].sum()) for e in np.unique(ep[m])}
                    d["net_gains_per_episode"] = successes_per_ep
                    dest[f"{bb}-{aa}"] = d
    (HERE / "analysis.json").write_text(json.dumps(out, indent=2))
    print("Verified", len(pins), "hashes and", out["summary_checks"], "saved summary means")
    for key,d in out["classes"].items():
        if key.startswith("guided/"):
            print(key, "n", [d["base"][k] for k in ("n_samples","n_contexts","n_episodes")])
            for label in ("base", "guided_0750", "guided_1500"):
                x=d[label]
                print(" ",label,round(x["outcome"]["est"],4),x.get("same_sample_views"))
            print(" final-base",d["guided_1500-base"]["difference"], "750-final", d["guided_1500-guided_0750"]["difference"])


if __name__ == "__main__":
    main()
