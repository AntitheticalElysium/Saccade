"""Match v4 and a shadow checkpoint on CPU. The v4 display reader is shared. Check its factual transfer first."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.readers import StateReader

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
V4 = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.session")
DEMO = importlib.import_module("artifacts.experiments.20261207_ap1p4_review.look_overlay")
PIXELS = importlib.import_module("artifacts.experiments.20261205_remake_display.factual")
READER = EXPS / "20261207_display_bundle/run/v4_ckpt10/display_ghosts.pt"
BASE = EXPS / "20261206_ap1_pacman_v4/run/world/ckpt_10.pt"
DEV = torch.device("cpu")


def pixels(frame):
    row = PIXELS.sprites(frame)
    return [None if row[k] is None else list(row[k][:2]) for k in ("pacman", *PIXELS.J.GHOSTS)]


def decode(reader, periphery):
    out = []
    for rows in periphery.split(64):
        for r in reader.read(rows.float()):
            out.append([r["pac"], *r["ghosts"], r["phase"]])
    return out


def sets(rows):
    return np.asarray([[x is not None for x in r[:5]] for r in rows], dtype=bool)


def longest_run(value):
    cuts = np.flatnonzero(np.diff(np.r_[False, value, False]))
    return int(max(cuts[1::2] - cuts[::2], default=0))


def stats(truth, decoded, active):
    a, b = sets(truth), sets(decoded)
    actual = np.array([[[np.nan, np.nan] if xy is None else xy for xy in row[:5]] for row in truth])
    guessed = np.array([[[np.nan, np.nan] if xy is None else xy for xy in row[:5]] for row in decoded])
    diff = actual - guessed
    diff[:, :, 0] = (diff[:, :, 0] + 112) % 224 - 112
    aligned = np.linalg.norm(diff, axis=-1) <= 8
    visible = a & active[:, None]
    miss = (~b) & visible
    return dict(frames=len(a), actual_active=int(active.sum()), visible=visible.sum(0).tolist(),
                misses=miss.sum(0).tolist(), within_8px=(visible & aligned).sum(0).tolist(),
                longest_pacman_miss=longest_run(miss[:, 0]),
                ghost_switches=int((b[1:, 1:] != b[:-1, 1:]).sum()),
                factual_ghost_switches=int((a[1:, 1:] != a[:-1, 1:]).sum()),
                phase_non_play_when_actual_play=sum(bool(x) and r[-1] != 0 for x, r in zip(active, decoded)))


@torch.inference_mode()
def screen(model, cfg, reader, episodes, roots):
    out = []
    for i, start, n, seed in roots:
        episode = episodes[i]
        fields = D.episode_fields(episode)
        n = min(n, episode.T - start + 1)
        rgb = D.frames_of(episode, start, start + n - 1)
        truth = list(map(pixels, rgb))
        active = fields["game_state"][start:start+n].numpy() == 0
        factual = decode(reader, model.perception.periphery(torch.from_numpy(rgb))[0])

        session = DEMO.Session(model, cfg, episodes, i, start, seed)
        actions = fields["actions_taken"][start - 1:start - 1 + n].numpy()
        dream, gaze = [], []
        for action in actions:
            observation = session.step(int(action))
            dream.append(observation.periphery)
            gaze.append(session.last_fix)
            if observation.terminal:
                break

        observed = decode(reader, torch.stack(dream))
        factual_result = stats(truth, factual, active)
        dream_result = stats(truth[:len(dream)], observed, active[:len(dream)])
        out.append(dict(episode=episode.key, prefix=start, seed=seed, visual_truth=truth, factual=factual_result,
                        sampled=dream_result, dream_stopped_early=len(dream) < n, gaze=gaze))
        print(episode.key, start, "factual", factual_result, "sampled", dream_result, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("label")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, cfg = V4.load(args.checkpoint, DEV)
    eps = D.load_split(cfg)["dev"]
    reader = StateReader(READER)
    roots = [(4, 96, 150, 1205)]
    for i in np.random.default_rng(261207).permutation(len(eps)):
        p = D.episode_fields(eps[i])["game_state"].numpy()
        if len(p) < 194 or not (p[111:128] == 0).all() or i == 4:
            continue
        roots.append((int(i), 112, 16, 44311 + int(i)))
        if len(roots) == 7:
            break
    data = dict(checkpoint_sha256=T.file_sha256(args.checkpoint),
                reader_checkpoint_sha256=reader.world_sha256, rows=screen(model, cfg, reader, eps, roots))
    (HERE / (args.label + ".json")).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
