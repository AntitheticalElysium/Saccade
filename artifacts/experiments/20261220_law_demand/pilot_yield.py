"""Stage 0: did Codex's trainable pilot world learn to use yield evidence? Codex's 20261220_joint_init final weights
(arm given on the command line; denoiser, Mamba without its read, heads, spatial reader) scored on the drink, cow and
plant conflicts of the 96 fresh worlds with 20261219_memory_demand/evidence.py's cases, harness and decoders, AP1's
context code (step 3). Compare with that study's canonical.json (AP1 world 1, same cases).

    PYTHONPATH=. python artifacts/experiments/20261220_law_demand/pilot_yield.py absent [worlds...]
    python artifacts/experiments/20261220_law_demand/pilot_yield.py summary absent
"""

import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "artifacts/experiments/20261219_memory_demand"))
sys.argv.append("--canonical")                                           # evidence.TAG = "canonical"
import evidence as EV                                                    # noqa: E402

OUT = HERE / "run"


def run(arm, worlds):
    sys.path.insert(0, str(ROOT / "artifacts/experiments/20261218_memory_in_belief"))
    import evaluate as E
    from evaluate import MM, R, S, torch
    code = E.M.shortcut_code
    E.M.shortcut_code = lambda s, e, k: code(s, 3 if (s, e, k) == (7, 2, 8) else e, k)
    assert E.M.shortcut_code(7, 2, 8) == 34
    m, head, *_ = E.models(str(ROOT / EV.CFG["checkpoint"]))
    ck = torch.load(ROOT / f"artifacts/experiments/20261220_joint_init/run/fit_{arm}.pt", map_location=E.DEV,
                    weights_only=False)
    assert ck["arm"] == arm and ck["next"] == 9                          # all nine cohorts trained
    weights = {k: v for k, v in ck["weights"].items() if not k.startswith("belief.read.")}
    m.belief.read = None
    missing, unexpected = m.load_state_dict(weights, strict=False)
    assert not unexpected and all(k.startswith("belief.read") for k in missing), (missing, unexpected)
    head.load_state_dict(ck["head"])
    pilot = {k: v.clone() for k, v in m.belief.state_dict().items()}
    read = S.load_reader(S.READER, S.CK, E.DEV)
    dec = E.decoders()
    arms = {"world_pilot": ("world", "pilot")}
    for w in worlds:
        dst = OUT / f"pilot_{arm}_{w}.npz"
        cs = EV.chosen(w)
        if dst.exists() or not cs:
            continue
        with torch.no_grad():
            x = R.data(w)
            R.device(x)
            x.model = m
            exp = MM.Experience(x, x.z)
            bps = {"pilot": E.beliefs(m, x, exp, read=False)[0]}
            rows = [("cross", c["t"] + 1, -1, -1, -1) for c in cs]
            n = EV.CFG["rows_per_call"]
            tok = np.concatenate([E.frames(m, read, x, rows[a:a + n], arms, bps, {"world": head}, {"pilot": pilot},
                                           keep_p=True)[0]["counter"] for a in range(0, len(rows), n)], 2)
        slot = np.array([c["slot"] for c in cs])
        pred = np.zeros(tok.shape[:3], int)
        for sl in (64, 65):
            tree, digit = dec[sl]
            sel = slot == sl
            pred[:, :, sel] = digit[tree.query(tok[:, :, sel, sl - 64].reshape(-1, 16).astype(float))[1]].reshape(pred[:, :, sel].shape)
        np.savez_compressed(dst, pred=pred, arms=np.array(list(arms)), **{k: np.array([c[k] for c in cs]) for k in cs[0]})
        print(w, len(cs), flush=True)


def summary(arm):
    EV.OUT, EV.TAG = OUT, f"pilot_{arm}"
    z = [dict(np.load(f)) for f in sorted(OUT.glob(f"pilot_{arm}_[0-9]*.npz"))]
    for f in z:
        f["true_digit"] = f["after"]                                     # decoder on truth is 100% (canonical.json)
    for i, f in enumerate(z):
        np.savez(OUT / f"tmp_{i}.npz", **f)
    EV.OUT, EV.TAG = OUT, "tmp"
    res = EV.summary()
    for f in OUT.glob("tmp_*.npz"):
        f.unlink()
    (EV.HERE / "tmp.json").rename(HERE / f"pilot_{arm}.json")
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--canonical"]
    if args[0] == "summary":
        print(json.dumps(summary(args[1]), indent=1))
    else:
        run(args[0], [int(a) for a in args[1:]] or list(range(EV.CFG["worlds"][0], EV.CFG["worlds"][1] + 1)))
