"""Replay identical inputs for longer than the launch checks on the frozen world."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from saccade import data as D

from .action_guidance import PlayerSupport
from .play import Acquisition, OVERLAY, load_reader, opening_episode
from .sampling_stability import AUDIT, FULL_READER, OUT, REFIT, STOP, validation_specs


def gap(visible, expected):
    best = 0
    for v, e in zip(visible.T, expected.T, strict=True):
        length = 0
        for miss in e & ~v:
            length = length + 1 if miss else 0
            best = max(best, length)
    return best


def make_cases(episodes):
    available = validation_specs(episodes)
    i, p = opening_episode(episodes)
    return [("live", i, p, 1205), *(available[k][:-1] for k in (0, 2, 4, 8, 10, 12))]


@torch.inference_mode()
def run(modes, capture=False):
    torch.set_num_threads(2)
    model, cfg = AUDIT.V4.load(STOP, torch.device("cuda"))
    episodes = D.load_split(cfg)["dev"]
    reader = load_reader(FULL_READER)
    eye = OVERLAY.get_eye(STOP, None)
    presets = {"stable": (.96, 1., 0., 0), "guided": (.96, 1.5, 0., 0), "eye20": (.96, 1., eye[-1], 0),
               "eye80": (.96, 1., .8, 0), "stable98": (.98, 1., 0., 0), "guided2": (.96, 2., 0., 0),
               "guidedeye": (.96, 1.5, eye[-1], 0), "burst": (.96, 2., 0., 2),
               "bursteye": (.96, 2., eye[-1], 2), "focused": (.96, 2., 0., 0),
               "focusedburst": (.96, 2., 0., 2)}
    results = {}
    for mode in modes:
        rho, guide, share, burst = presets[mode]
        support = PlayerSupport(reader, torch.device("cuda")) if mode.startswith("focused") else None
        results[mode] = []
        for name, i, p, seed in make_cases(episodes):
            f = D.episode_fields(episodes[i])
            keys = f["actions_taken"][p-1:p+95].numpy()
            args = SimpleNamespace(episode=i, prefix=p, seed=seed, stable_sampling=True,
                                   noise_correlation=rho, action_guidance=guide, action_burst=burst,
                                   capture_evidence=capture, guide_support=support)
            session = Acquisition(model, cfg, episodes, args, (*eye[:-1], share) if share else None)
            times, fij, guided_eye, rewards, frames, features = [], [], [], [], [], []
            for key in keys:
                obs, fix, dt = session.advance(int(key))
                frames.append(obs.periphery.numpy())
                if capture:
                    features.append(obs.physical.half().numpy())
                rewards.append(obs.reward)
                times.append(dt)
                fij.append(fix)
                guided_eye.append(session.learned_look)
                if obs.terminal:
                    break
            z = np.stack(frames)
            decoded = REFIT.P.decode(reader, torch.from_numpy(z))
            images = D.frames_of(episodes[i], p, p+len(z)-1)
            truth = [REFIT.P.pixels(rgb) for rgb in images]
            ph = np.asarray(f["game_state"][p:p+len(z)])
            score = REFIT.P.stats(truth, decoded, ph==0)
            a = np.asarray([[x is not None for x in r[:5]] for r in truth])
            b = np.asarray([[x is not None for x in r[:5]] for r in decoded])
            score.update(pac_gap=gap(b[:,:1],a[:,:1]), ghost_gap=gap(b[:,1:],a[:,1:]),
                         pac_toggles=int(((b[:-1,:1]!=b[1:,:1])&a[:-1,:1]&a[1:,:1]).sum()),
                         ghost_toggles=int(((b[:-1,1:]!=b[1:,1:])&a[:-1,1:]&a[1:,1:]).sum()),
                         ghost_false=int((b[:,1:]&~a[:,1:]&(ph==0)[:,None]).sum()))
            result = dict(name=name, episode=episodes[i].key, index=i, prefix=p, terminal=session.terminal,
                          total_reward=float(sum(rewards)), p50_ms=float(np.median(times[1:])*1000),
                          p95_ms=float(np.quantile(times[1:],.95)*1000), learned_looks=int(sum(guided_eye)), **score)
            np.savez(OUT/f"long-{mode}-{name}.npz", periphery=z, initial=session.initial_tokens.numpy(),
                     rewards=rewards, fixation=fij, eye=guided_eye, keys=keys[:len(z)],
                     **({"physical": np.stack(features)} if capture else {}))
            results[mode].append(result)
            print(mode, result, flush=True)
        (OUT / ("long-"+"-".join(modes)+".json")).write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="+", choices=("stable", "guided", "eye20", "eye80", "stable98", "guided2",
                                                     "guidedeye", "burst", "bursteye", "focused", "focusedburst"))
    parser.add_argument("--capture-evidence", action="store_true")
    args = parser.parse_args()
    run(args.modes, args.capture_evidence)
