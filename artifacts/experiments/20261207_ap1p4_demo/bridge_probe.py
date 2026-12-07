"""Read-only coverage, false sightings and location error of a short actor bridge."""
import argparse
import json

import numpy as np
import torch

from saccade import data as D

from .actor_bridge import ActorBridge
from .actor_evidence import Supplement
from .hidden_evidence import labels
from .long_probe import gap, make_cases
from .play import load_reader
from .sampling_stability import FULL_READER, OUT, STOP, REFIT, validation_specs


def sequence(reader, z, true, active, supplement=None, physical=None):
    outputs = {}
    facts = true.numpy()
    valid = np.isfinite(facts[..., 0])
    reads = []
    # Avoid retaining the ghost transformer's full multi-frame attention.
    for part in torch.as_tensor(z).float().split(24):
        reads.extend(reader.read(part))
    arms = {"raw": None, "hold1": ActorBridge(1), "hold2": ActorBridge(2),
            "motion2": ActorBridge(2, motion=True)}
    if supplement is not None:
        recovered = [supplement.step(r, p) for r, p in zip(reads, torch.from_numpy(physical), strict=True)]
        recovered_player = [{**r, "pac": q["pac"]} for r, q in zip(reads, recovered, strict=True)]
        arms.update(hidden=None, hidden_hold1=ActorBridge(1), hidden_player=ActorBridge(1))
    for name, bridge in arms.items():
        source = recovered_player if name == "hidden_player" else recovered if name.startswith("hidden") else reads
        result = [bridge.step(r) for r in source] if bridge is not None else source
        points = np.array([[a if a is not None else (np.nan, np.nan) for a in (r["pac"], *r["ghosts"])] for r in result])
        visible = np.isfinite(points[..., 0])
        dist = points - facts
        dist[..., 0] = (dist[..., 0] + 112) % 224 - 112
        switches = (visible[1:] != visible[:-1]) & valid[1:] & valid[:-1] & active[1:, None] & active[:-1, None]
        outputs[name] = dict(miss=(valid & ~visible).sum(0).tolist(), wrong=(~valid & visible).sum(0).tolist(),
                             within8=(np.linalg.norm(dist, axis=-1) <= 8).sum(0).tolist(),
                             flicker=switches.sum(0).tolist(), pac_gap=gap(visible[:, :1], valid[:, :1]),
                             ghost_gap=gap(visible[:, 1:], valid[:, 1:]))
    return outputs


def combine(entries):
    ans = {}
    for name in entries[0]:
        ans[name] = {}
        for k, v in entries[0][name].items():
            a = np.array([x[name][k] for x in entries])
            ans[name][k] = (a.max(0) if k.endswith("gap") else a.sum(0)).tolist()
    return ans


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = torch.load(STOP, mmap=True, weights_only=False, map_location="cpu")["cfg"]
    eps = D.load_split(cfg)["dev"]
    who = load_reader(FULL_READER)
    if args.modes:
        supplement = Supplement(who, OUT/"hidden-reader.pt")
        result = {}
        for mode in args.modes:
            data = []
            for name, i, p, _ in make_cases(eps):
                e = eps[i]
                with np.load(OUT/f"long-{mode}-{name}.npz") as z:
                    n = len(z["periphery"])
                    rgb = D.frames_of(e, p, p+n-1)
                    phase = D.episode_fields(e)["game_state"][p:p+n].numpy()
                    data.append(sequence(who, z["periphery"], labels(rgb), phase == 0, supplement, z["physical"]))
            result[mode] = combine(data)
        (OUT/"hidden-long.json").write_text(json.dumps(result, indent=2)+"\n")
        print(result)
        return
    net, _ = REFIT.frozen_encoder(STOP)
    recorded, imagined = [], []
    excluded = set()
    for name, i, p, _, n in validation_specs(eps):
        e = eps[i]
        excluded.add(e.key)
        rgb = D.frames_of(e, p, p+n-1)
        phase = D.episode_fields(e)["game_state"][p:p+n].numpy()
        true = labels(rgb)
        with np.load(OUT/f"noise96-{name}.npz") as archive:
            z = archive["periphery"]
        imagined.append(sequence(who, z, true[:len(z)], phase[:len(z)] == 0))
        real = net.periphery(torch.from_numpy(rgb))[0].float()
        recorded.append(sequence(who, real, true, phase == 0))
    lifecycle = []
    rng = np.random.default_rng(2758)
    for i in rng.permutation(len(eps)):
        e = eps[i]
        if e.key in excluded or e.T < 65:
            continue
        ph = D.episode_fields(e)["game_state"].numpy()
        cuts = np.flatnonzero((ph[1:] != ph[:-1]) & (ph[1:] != 5)) + 1
        cuts = cuts[(cuts >= 12) & (cuts < e.T-16)]
        if not len(cuts):
            continue
        t = int(rng.choice(cuts))
        rgb = D.frames_of(e, t-12, t+16)
        real = net.periphery(torch.from_numpy(rgb))[0].float()
        lifecycle.append(sequence(who, real, labels(rgb), ph[t-12:t+17] == 0))
        if len(lifecycle) == 30:
            break
    result = {"real": combine(recorded), "imagined": combine(imagined), "lifecycle": combine(lifecycle)}
    (OUT/"bridge-probe.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
