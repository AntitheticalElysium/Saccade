"""Audit the actual release tape and continuation schedule without GPU or image decoding."""
from collections import Counter
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, model as M, predictive_eye as PE

FT = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.train")
HERE = Path(__file__).resolve().parent
PRODUCTION = HERE.parent / "20261206_pacman_production" / "run"


def gather_metadata(episodes, records, offsets, sensor):
    shape = len(records), len(records[0])
    valid = np.zeros(shape, bool)
    uid = np.zeros(shape, np.int64)
    indexes = np.zeros(shape, np.int64)
    ts = np.zeros(shape, np.int64)
    reward = np.zeros(shape, np.float32)
    for i, row in enumerate(records):
        for j, item in enumerate(row):
            if item is None:
                continue
            idx, id_, t = item[:3]
            valid[i, j] = True
            uid[i, j], indexes[i, j], ts[i, j] = id_, idx, t
            if t:
                reward[i, j] = episodes[idx]["reward"][t]
    return dict(valid=valid, episode=uid, episode_index=indexes, ts=ts, reward=reward)


def monitor_tape(ck, cfg, e):
    rows = list(map(json.loads, (PRODUCTION / "monitor_episodes.jsonl").read_text().splitlines()))
    for q in rows:
        q["reward"] = np.r_[0, np.diff(q["score"])]
    episodes = D.load_split(cfg)["monitor"]
    by_key = {r["key"]: r for r in rows}
    rows = [by_key[x.key] for x in episodes]
    rows = [dict(row, T=ep.T) for row, ep in zip(rows, episodes)]
    for row, ep in zip(rows, episodes):
        np.testing.assert_array_equal(row["reward"][1:], D.episode_fields(ep)["rewards"].numpy())
    streams = D.Streams([SimpleNamespace(T=r["T"]) for r in rows], e["streams"], cfg["data"]["context_prefix"], e["seed"])
    edges = ck["model"]["outcome.edges"]
    bins = len(ck["model"]["outcome.bin_value"])

    def bins_of(r):
        return ((M.SYMLOG(r) - edges[0]) / (edges[-1] - edges[0]) * bins).floor().long().clamp(0, bins - 1)

    outcome = SimpleNamespace(bin_of=bins_of, bin_value=torch.zeros(1))
    all_sites = []
    forward_occurrences = {}
    with patch.object(D, "gather", lambda _eps, records, offsets, sensor: gather_metadata(rows, records, offsets, sensor)):
        for c in range(e["chunks"]):
            chunk = streams.next(e["steps"])
            ridx = PE.select_sites(chunk, SimpleNamespace(outcome=outcome), streams.prefix, e["sites"],
                                   np.random.default_rng([e["seed"], c]))
            for x, t in ridx:
                i = int(chunk["episode_index"][x, t])
                u = int(chunk["episode"][x, t])
                forward_occurrences[u] = rows[i]["key"]
                reward = float(chunk["reward"][x, t + 1])
                all_sites.append((u, i, int(chunk["ts"][x, t + 1]), reward))
    rare = [x for x in all_sites if bins_of(torch.tensor(x[-1])) != bins_of(torch.tensor(0.0))]
    targets = Counter(int(z[-1]) for z in rare)
    rarity = Counter(int(np.count_nonzero([x[-1] != 0])) for x in all_sites)
    events = {name: [x for x in all_sites if x[2] in rows[x[1]]["events"].get(name, ())]
              for name in ("ready_restart", "death", "game_over", "fruit_eaten", "energizer_eaten", "pellet")}
    return dict(monitor_games=len(rows), sampled_games=len(set(forward_occurrences.values())),
                sampled_stream_occurrences=len(forward_occurrences), reward_sites=len(rare),
                n_sites=len(all_sites), reward_hist=targets, nonzero_rewards=int(rarity[1]),
                parent_games=len({rows[x[1]]["parent"] for x in all_sites}),
                event_sites={name: len(q) for name, q in events.items()})


def main():
    cfg = FT.check_recipe(FT.recipe())
    ck = torch.load(FT.SOURCE, map_location="cpu", weights_only=False, mmap=True)
    every = cfg["p1"]["frames"] * cfg["p1"]["checkpoint_every_fraction"]
    base = ck["state"]["frames"]
    n_start = int(base // every) + 1
    checkpoints = {name: round((name * every - base) / FT.FRAMES_PER_UPDATE)
                   for name in range(n_start, n_start + 10)}
    opt = ck["opt"]["param_groups"][0]
    eye = cfg["fixation"]["predictive_eye"]
    spacing = eye["label_interval"]
    first_label = int(np.ceil((spacing - (base - eye["label_after_frames"]) % spacing) / FT.FRAMES_PER_UPDATE))
    remaining_labels = int(np.ceil(eye["bootstrap_sites"] / eye["sites"])) - 1
    shadow = first_label + remaining_labels * (spacing // FT.FRAMES_PER_UPDATE)
    report = dict(source_state=ck["state"], checkpoint_relative_updates=checkpoints, final_update_budget=FT.UPDATES,
                  betas=opt["betas"], lr_zero_shadow_updates=shadow,
                  old_moment_multipliers=[float(x ** shadow) for x in opt["betas"]],
                  gate=monitor_tape(ck, cfg, FT.CE.EVAL))
    (HERE / "run" / "contracts.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
