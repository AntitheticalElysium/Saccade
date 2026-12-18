"""Sanity checks across the committed per-event, per-question and resource diagnostics."""

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def get(stem):
    return json.loads((ROOT / (stem + ".json")).read_text())


def main():
    out = {}
    e = get("events")
    z = dict(np.load(ROOT / "events.npz"))
    sel = z["tag"] == "on"
    assert sel.sum() == 380 and set(z["world"][sel]) == set(range(216, 312)) - {273}
    assert not z["visible"].any()
    assert np.unique(z["world"][sel], return_counts=True)[1].tolist() == [4] * 95
    assert np.isfinite(z["score"]).all() and z["score"].shape == (1306, 21, 4, 8)
    assert ((z["sleep"]) == np.isin(z["tag"], ["anchor", "on", "hold"])).all()
    old = dict(np.load(ROOT.parent / "20261218_request_context" / "predictions.npz"))
    keys = {(w, t) for w in range(216, 312) for t in old[f"{w}/p_t"]}
    assert not set(zip(z["world"][sel], z["t"][sel])) & keys
    for name in ("request_context", "latest_adapter", "empty", "identity"):
        cols = [i for i, k in enumerate(z["arms"]) if k.rstrip("01") == name]
        sc = z["score"][sel][:, cols].astype(float)
        expected = e["on"]["levels"][name]
        np.testing.assert_allclose(sc[:, :, :, 4].mean(), expected["mse"])
        np.testing.assert_allclose((sc[:, :, :, 1] > 0.5).mean(), expected["near_other"])
        np.testing.assert_allclose(
            sc[:, :, :, 2] + sc[:, :, :, 1] ** 2 * sc[:, :, :, 3], sc[:, :, :, 0], atol=2e-6
        )
    delta = e["on"]["contrasts"]["request_context-empty"]
    out["excess_along_sleep_axis"] = 1 - delta["orthogonal"]["value"] / delta["map"]["value"]
    out["new_onsets"] = int(sel.sum())
    out["recall"] = get("audit")["recall"]["request_context_recall"]
    assert np.isclose(sum(out["recall"]["by_fit"]) / 2288, out["recall"]["accuracy"])
    laws = get("laws")
    delayed = get("delayed")
    a = [r for b in laws["batches"].values() for r in b["strict"]]
    b = [r for batch in delayed["batches"].values() for r in batch["strict"]]
    assert len(a) == len(b) == 1446 and all(all(r[k] == s[k] for k in r) for r, s in zip(a, b))
    out["horizons"] = {
        t: [
            sum(x["reward" + str(t)] for x in b),
            sum(x["cont" + str(t)] for x in b),
            sum(x["seen"] >= t for x in b),
        ]
        for t in (1, 8, 16, 32, 64, 128)
    }
    assert get("reach")["all"]["n"] == get("hud")["all"]["n"] == 752
    assert get("exposure")["fit_eligible"]["still"] == 0
    assert set(get("cue")["combined0"][k] for k in ["bp_unique", "key_unique", "projected"]) == {1}
    tr = dict(np.load(ROOT / "transfer.npz"))
    for field in ("world", "t", "tag", "cls", "c", "den_all"):
        assert np.array_equal(tr[field], np.concatenate([old[f"{w}/p_{field}"] for w in range(216, 312)]))
    assert np.isfinite(tr["allmse"]).all()
    for name in ["identity", "support", "latest_adapter", "plain_identity"]:
        take = [j for j, x in enumerate(tr["arms"]) if x.rstrip("01") == name]
        assert len(take) == 2
        ch = tr["tag"] == "change"
        np.testing.assert_allclose(
            (tr["hard"][ch][:, take] == tr["cls"][ch, None, None]).mean(),
            get("transfer")["change"][name]["acc"]["value"],
        )
    print(out)
    (ROOT / "verified.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
