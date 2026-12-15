"""The demo display's reader bundle, refitted for any Pac-Man checkpoint (the user, 12-07: AP1-P4 and its fine-tune).

The 12-05 bundle (`20261205_remake_display/run/display_ghosts.pt`, read by `artifacts/pacman_display`) was fitted on v2.
Every stage read its tokens from the world test's archive (`ARCHIVE/tokens_{train,dev}.npz`: every frame of 88 TRAIN
and 167 DEV v2-corpus games, with the games' own positions and frightened labels). Here the same frames are encoded by
the new checkpoint's encoder into a parallel archive. The same stages then run unchanged, pointed at it, in their 12-05
order. The labels are the games' (positions, frightened) or read from the frames' pixels, so no stage depends on the
world except through its tokens.
1. archive: P = the checkpoint's periphery tokens of the archive's frames; pos, scared and offsets copied.
2. tracker: Pac-Man's tracker, the world test's fit_tracker on the TRAIN archive. That is how v2's was fitted (its
   bundle's player is that tracker exactly), not the state display's quick fit_player.
3. readers: 20261205_state_display/fit.py main(): heads, threats and calibration, with the tracker from step 2.
4. refined: fit.py main --refine (independent position-or-absence readers).
5. display: visibility.py main (presence).
6. detail: fit_detail.py main (pellets, power pellets, heading, fruit), from the 12-05 detail tape and jobs (copied).
7. motion: fit_motion.py main (causal heading, fruit threshold).
8. ghosts: the 12-05 ghost fit (20261205_remake_display/ghosts.py, its cached pixel labels), on the GPU
   (20261206_ap1_pacman_v4/ghosts_v4.fit: same seed, steps and schedule).
9. factual: the display's own error, the 12-05 round trip (20261205_remake_display/factual.py): 16 real DEV segments'
   tokens -> the new bundle -> the remake's renderer, judged against the real frames (run/factual_<name>.json, .mp4).
Out: run/<name>/display_ghosts.pt (the display's bundle, bound to the checkpoint's SHA-256) and each stage's report.
PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261207_display_bundle.bundle CKPT NAME [FROM_STAGE]"""
import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display import readers as R

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
FIT = importlib.import_module("artifacts.experiments.20261205_state_display.fit")
VIS = importlib.import_module("artifacts.experiments.20261205_state_display.visibility")
DET = importlib.import_module("artifacts.experiments.20261205_state_display.fit_detail")
MOT = importlib.import_module("artifacts.experiments.20261205_state_display.fit_motion")
GH = importlib.import_module("artifacts.experiments.20261205_remake_display.ghosts")
FA = importlib.import_module("artifacts.experiments.20261205_remake_display.factual")
DIAG = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
G4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.ghosts_v4")
V2 = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}
STAGES = ("archive", "tracker", "readers", "refined", "display", "detail", "motion", "ghosts", "factual")
ORIGIN = R.ARCHIVE                                                       # the 12-05 archive (v2's tokens)


@torch.no_grad()
def archive(ckpt, out):
    """Stage 1: the archive's frames through the checkpoint's encoder (GPU), the archive's labels copied."""
    source = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    enc = M.Perception(source["cfg"]).cuda().eval()
    enc.load_state_dict({k.removeprefix("perception."): v for k, v in source["model"].items() if k.startswith("perception.")})
    split = D.load_split(V2)
    for name in ("train", "dev"):
        with np.load(ORIGIN / f"tokens_{name}.npz") as z:
            old = {k: z[k] for k in z.files}
        eps = split[name][:len(old["offsets"]) - 1]
        np.testing.assert_array_equal(D.frame_offsets(eps), old["offsets"])
        P = G4.tokens(enc, eps, range(len(eps))).numpy()
        assert P.shape == old["P"].shape and P.dtype == old["P"].dtype
        np.savez(out / f"tokens_{name}.npz", P=P, pos=old["pos"], scared=old["scared"], offsets=old["offsets"])
        print("archive", name, P.shape, flush=True)


def tracker(out):
    """Stage 2: the world test's tracker fit on the new archive (as diagnose.fit fitted v2's)."""
    DIAG.DEV = torch.device("cuda")
    with np.load(out / "tokens_train.npz") as tr, np.load(out / "tokens_dev.npz") as dv:
        trk = DIAG.fit_tracker(tr["P"], tr["pos"])
        r, pos = DIAG.apply(trk, dv["P"], "tracker"), dv["pos"]
    has, found = np.isfinite(pos[:, 0]), np.isfinite(r[:, 0])
    err = DIAG.gap(r[has & found, :2], pos[has & found])
    report = {"present_found": float(found[has].mean()), "absent_found": float(found[~has].mean()),
              "median_px": float(np.median(err)), "within_8px": float((err <= 8).mean())}
    torch.save({"tracker": {k: v.cpu() for k, v in trk.state_dict().items()}}, out / "tracker.pt")
    (out / "tracker.json").write_text(json.dumps(report, indent=2) + "\n")
    print("tracker", report, flush=True)


def run(main, argv):
    old, sys.argv = sys.argv, [sys.argv[0], *argv]
    try:
        main()
    finally:
        sys.argv = old


def main():
    ckpt, name = Path(sys.argv[1]).resolve(), sys.argv[2]
    first = STAGES.index(sys.argv[3]) if len(sys.argv) > 3 else 0
    out = HERE / "run" / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("detail_jobs.json", "detail.jsonl"):                       # the 12-05 detail tape and its jobs (inputs)
        if not (out / f).exists():
            shutil.copy(EXP / "20261205_state_display" / "run" / f, out / f)
    for f in ("fit", "cal", "dev"):                                      # the 12-05 ghost pixel labels (world-free)
        if not (out / f"ghost_labels_{f}.npz").exists():
            shutil.copy(GH.RUN / f"ghost_labels_{f}.npz", out / f"ghost_labels_{f}.npz")
    original = D.load_split
    D.load_split = lambda cfg: original(V2)                              # every stage reads the archive's v2 games
    for module in (R, FIT, VIS, DET, MOT, GH, FA):
        module.ARCHIVE = out
    FA.HERE, FA.READER = HERE, out / "display_ghosts.pt"
    DET.HERE = MOT.HERE = out
    GH.RUN, GH.BASE, GH.fit = out, out / "display_detail.pt", G4.fit
    trk = lambda: torch.load(out / "tracker.pt", map_location="cpu", weights_only=True)["tracker"]
    FIT.fit_player = lambda head, train, ids, rng: head.load_state_dict(trk())   # step 2's tracker, not fit_player
    for stage in STAGES[first:]:
        print("stage", stage, flush=True)
        if stage == "archive":
            archive(ckpt, out)
        elif stage == "tracker":
            tracker(out)
        elif stage == "readers":
            run(FIT.main, ["--checkpoint", str(ckpt), "--out", str(out / "readers.pt")])
        elif stage == "refined":
            run(FIT.main, ["--checkpoint", str(ckpt), "--refine", str(out / "readers.pt"), "--out", str(out / "refined.pt")])
        elif stage == "display":
            run(VIS.main, ["--base", str(out / "refined.pt"), "--out", str(out / "display.pt")])
        elif stage == "detail":
            run(DET.main, [])
        elif stage == "motion":
            MOT.main()
        elif stage == "ghosts":
            GH.main()
        else:
            FA.main(tag=f"factual_{name}")
    bundle = torch.load(out / "display_ghosts.pt", map_location="cpu", weights_only=True)
    assert bundle["world_sha256"] == T.file_sha256(ckpt) and torch.equal(bundle["player"]["cell.weight"], trk()["cell.weight"])
    print("bundle", out / "display_ghosts.pt", sorted(bundle), flush=True)


if __name__ == "__main__":
    main()
