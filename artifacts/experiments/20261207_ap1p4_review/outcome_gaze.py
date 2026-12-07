"""Same world, history, command and noise. Intervene only on the current dreamed look."""
import importlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D

from .look_overlay import V4, Session
from .ready_cap import OLD, HERE
from .contracts import PRODUCTION

FORK = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.dream_gate").fork
WINDOWS = ((2, 2), (2, 6), (6, 2), (6, 6))


def sites(episodes):
    ledger = {q["key"]: q for q in map(json.loads, (PRODUCTION / "dev_episodes.jsonl").read_text().splitlines())
              if q["stratum"] == "complete"}
    out = {k: [] for k in ("pellet", "fruit_eaten", "game_over")}
    for i in np.random.default_rng(610235).permutation(len(episodes)):
        episode = episodes[i]
        if episode.key not in ledger:
            continue
        e = ledger[episode.key]
        for kind, rows in out.items():
            event = [t for t in e["events"].get(kind, []) if 112 <= t <= episode.T]
            if event and len(rows) < 4:
                rows.append((int(i), event[len(event) // 2]))
        if all(len(roots) >= 4 for roots in out.values()):
            return out
    raise ValueError("Insufficient roots")


@torch.inference_mode()
def verify():
    torch.set_num_threads(2)
    m, cfg = V4.load(OLD.CHECKPOINT, torch.device("cpu"))
    episodes = D.load_split(cfg)["dev"]
    native = m.outcome.features
    report = []
    for name, roots in sites(episodes).items():
        for i, t in roots:
            typ = D.episode_fields(episodes[i])
            action, reward = int(typ["actions_taken"][t - 1]), typ["rewards"][t - 1].float().reshape(1)
            baseline = Session(m, cfg, episodes, i, t, 620832 + i)
            sampled, probabilities, ends = [], [], []

            def capture(predicted, embed):
                h = native(predicted, embed)
                probabilities.append(m.outcome.bin_logp(h).exp()[0].numpy())
                ends.append(float(m.outcome.cont_logit(h, reward).neg().sigmoid()[0]))
                return h

            for row, column in WINDOWS:
                copy = FORK(baseline)
                copy.mean = copy.std = None

                def choose(*unused):
                    return torch.tensor([[[row, column]]], dtype=torch.long)

                copy.eye = SimpleNamespace(choose=choose)
                with patch.object(m.outcome, "features", capture):
                    sampled.append(copy.step(action))
                assert copy.last_fix == (row, column)
            for x in sampled[1:]:
                torch.testing.assert_close(x.periphery, sampled[0].periphery, atol=0, rtol=0)
            p = np.stack(probabilities)
            variation = np.abs(p[:, None] - p[None, :]).sum(-1) / 2
            report.append(dict(event=name, game=episodes[i].key, frame=t, reward=float(reward),
                               max_reward_total_variation=float(np.max(variation)),
                               reward_modes=p.argmax(-1).tolist(), sample_rewards=[x.reward for x in sampled],
                               terminal_probabilities=ends, sampled_terminal=[x.terminal for x in sampled]))
    (HERE / "run" / "outcome_gaze.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    verify()
