"""The display's own error: real DEV frames' tokens (AP1-P v2's perception, cached by the world test) -> the readers
-> the remake's renderer, judged against the real frames with the world test's pixel judge. CPU only.
python -m artifacts.experiments.20261205_remake_display.factual"""
import importlib
import json
from pathlib import Path

import imageio
import numpy as np

from saccade import data as D
from artifacts.pacman_display.readers import ARCHIVE, StateReader
from artifacts.pacman_display.remake import Remake
from artifacts.pacman_display.state import Scene

J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
HERE = Path(__file__).resolve().parent
READER = HERE / "run" / "display_ghosts.pt"                             # the refit (ghosts.py); before it, the state
                                                                        # display's display_detail.pt (run/factual.json)
CFG = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}


def sprites(f):
    """Pac-Man and each ghost colour's largest blob centre, and the frightened blobs, in the maze rows."""
    x = f[24:272, J.PAD:J.PAD + 224]
    out = {"pacman": J.pacman(f)}
    for name in (*J.GHOSTS, "scared"):
        b = sorted(J.blobs(J.near(x, J.COLOURS[name], J.TOL[name]), J.MIN_AREA[name], J.PAD, 24), key=lambda q: -q[2])
        out[name] = b[0] if b and name != "scared" else (b if name == "scared" else None)
    return out


def compare(real, shown):
    """Pixel agreement over the screen and the maze rows, and the judge's sprites and pellets on both."""
    r, s = real[:, J.PAD:J.PAD + 224].astype(int), shown[:, J.PAD:J.PAD + 224].astype(int)
    same = (np.abs(r - s).max(-1) <= 24)
    out = {"screen_same": same.mean(), "maze_same": same[24:272].mean()}
    a, b = sprites(real), sprites(shown)
    for name in ("pacman", *J.GHOSTS):
        out[f"{name}_present"] = (a[name] is not None, b[name] is not None)
        if a[name] is not None and b[name] is not None:
            out[f"{name}_px"] = float(np.hypot((a[name][0] - b[name][0] + 112) % 224 - 112, a[name][1] - b[name][1]))
    out["scared"] = (len(a["scared"]), len(b["scared"]))
    pa, pb = J.pellet_states(real), J.pellet_states(shown)
    seen = (pa >= 0) & (pb >= 0)
    out["pellets_same"], out["pellets_seen"] = int((pa[seen] == pb[seen]).sum()), int(seen.sum())
    return out


def main(n=16, length=150, seed=1205, tag="factual_ghosts"):
    eps = D.load_split(CFG)["dev"]
    with np.load(ARCHIVE / "tokens_dev.npz") as z:
        P, offsets = z["P"], z["offsets"]
    eps = eps[:len(offsets) - 1]
    reader, rng, rows, video, remake = StateReader(READER), np.random.default_rng(seed), [], [], None
    for e in rng.permutation(len(eps)):
        ep, f = eps[e], D.episode_fields(eps[e])
        if ep.T < length + 1:
            continue
        a = int(rng.integers(0, ep.T + 1 - length))
        rewards, level = f["rewards"].double().numpy(), int(f["level"][a])
        real = D.frames_of(ep, a, a + length - 1)
        reads = reader.read(P[offsets[e] + a:offsets[e] + a + length])
        remake = remake or Remake(level, 0)
        scene = Scene(level, rewards[:a].sum())
        for i, r in enumerate(reads):
            shown = np.pad(remake.draw(scene.step(r, 0 if i == 0 else rewards[a + i - 1])), ((0, 0), (J.PAD, J.PAD), (0, 0)))
            row = compare(real[i], shown)
            row.update(phase=(int(f["game_state"][a + i]), r["phase"]), lives=(int(f["lives"][a + i]), r["lives"]))
            rows.append(row)
            if len(video) < 3 * length:
                video.append(np.concatenate([real[i][:, J.PAD:J.PAD + 224], np.zeros((288, 8, 3), np.uint8),
                                             shown[:, J.PAD:J.PAD + 224]], 1))
        print(f"episode {ep.key} frames {a}-{a + length - 1}", flush=True)
        if len(rows) >= n * length:
            break
    remake.close()
    report = {"frames": len(rows), "segments": len(rows) // length,
              "screen_pixels_within_24": float(np.mean([r["screen_same"] for r in rows])),
              "maze_pixels_within_24": float(np.mean([r["maze_same"] for r in rows])),
              "pellet_sites_agree": sum(r["pellets_same"] for r in rows) / sum(r["pellets_seen"] for r in rows),
              "phase_agree": float(np.mean([a == b for a, b in (r["phase"] for r in rows)])),
              "lives_agree": float(np.mean([a == b for a, b in (r["lives"] for r in rows)]))}
    for name in ("pacman", *J.GHOSTS):
        pres = np.array([r[f"{name}_present"] for r in rows])
        px = np.array([r[f"{name}_px"] for r in rows if f"{name}_px" in r])
        report[name] = {"real_present": int(pres[:, 0].sum()), "shown_when_real": float(pres[pres[:, 0], 1].mean()),
                        "shown_when_real_absent": float(pres[~pres[:, 0], 1].mean()) if (~pres[:, 0]).any() else None,
                        "median_px": float(np.median(px)), "within_4px": float((px <= 4).mean())}
    sc = np.array([r["scared"] for r in rows])
    report["frightened"] = {"frames_with_real": int((sc[:, 0] > 0).sum()), "count_agree": float((sc[:, 0] == sc[:, 1]).mean()),
                            "count_agree_when_real": float((sc[sc[:, 0] > 0, 0] == sc[sc[:, 0] > 0, 1]).mean())}
    (HERE / "run" / f"{tag}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    imageio.mimwrite(HERE / "run" / f"{tag}_side_by_side.mp4",
                     [np.kron(v, np.ones((2, 2, 1), np.uint8)) for v in video], fps=10, quality=9, macro_block_size=8)


if __name__ == "__main__":
    main()
