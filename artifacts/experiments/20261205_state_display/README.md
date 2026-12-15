# Saccade world display: the state readers

**The readers fitted here now feed the remake-look display** (user, 12-05 evening: it must look exactly like the
remake Saccade learned from). The schematic view of the first two rounds (original markers, coarse fields, grouped
pellets) was replaced by the remake's own renderer: `../20261205_remake_display/RESULTS.md`.
- Its code and renders were removed (12-05, the user): `verify.py`, the structure-field refit (`terrain_refit.py`) and the schematic playbacks. Their measurements stay in `run/*.json`.
- The readers, their fits and their metrics below and in RESULTS.md / DETAIL_RESULTS.md stand.
- The display reads per-site pellets and frightened ghosts straight from these heads. It does not use the grouped
  counts.

## Play the native checkpoint

```bash
.venv/bin/python -m artifacts.pacman_display --episode 4 --prefix 1032 [--device cuda]
```

Arrows / WASD steer, Space pauses, R restarts, Esc quits. The world loads no real frame after its warm prefix; the held
key is its only input. The display uses the detailed bundle (`run/display_detail.pt`), bound to the world by SHA-256.

## Connect a new checkpoint (e.g. persistent context)

The live loop supports the persistent record path. A reader is bound to the SHA-256 of the world that encoded its
training tokens.
- The generic refit (`fit.py --checkpoint ... --out ...`, CPU, frozen perception) produces the basic bundle.
- The display needs the detailed bundle: `fit_detail.py` and `fit_motion.py` on that checkpoint's encodings.
- Then repeat the factual round trip (`../20261205_remake_display/factual.py`) before trusting what it shows.
