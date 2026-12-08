"""Read native reward/continuation predictions on exact events in the fresh v4 DEV ledger."""
import json

import numpy as np
import torch

from .events import CHECKPOINT, DEV, HERE, LOC, V4, D, M, T, fields, rgb

LEDGER = HERE.parent / "20261206_pacman_production/run/dev_episodes.jsonl"


def panel(episodes):
    ledger = {r["key"]: r for r in map(json.loads, LEDGER.read_text().splitlines())
              if r["stratum"] == "complete"}
    names = ("pellet", "fruit_eaten", "fruit_eaten_bell", "fruit_eaten_key", "fruit_timeout",
             "energizer_eaten", "extra_life")
    cohorts = {name: [] for name in names}
    rng = np.random.default_rng(41033)
    for i in rng.permutation(len(episodes)):
        ep = episodes[i]
        if ep.key not in ledger:
            continue
        row = ledger[ep.key]
        f = fields(ep)
        reward = np.diff(row["score"])
        np.testing.assert_array_equal(f["rewards"], reward)
        np.testing.assert_array_equal(f["actions_taken"], row["actions"])
        np.testing.assert_array_equal(f["game_state"], row["phase"])
        for name, roots in cohorts.items():
            hits = [t for t in row["events"].get(name, ()) if t >= 96 and t < ep.T]
            if name == "pellet":
                # Pick an unambiguous +10 and match a separate no-score frame in active play.
                hits = [t for t in hits if reward[t - 1] == 10]
            if hits:
                t = int(rng.choice(hits))
                roots.append((int(i), t))
    selected = {k: v[:16 if k in ("pellet", "fruit_eaten", "energizer_eaten") else 12] for k, v in cohorts.items()}
    keep = []
    for i, t in selected["pellet"]:
        f = fields(episodes[i])
        for s in range(t - 1, max(95, t - 20), -1):
            if f["rewards"][s - 1] == 0 and f["game_state"][s] == 0 and f["game_state"][s - 1] == 0:
                keep.append((i, s))
                break
    selected["no_score"] = keep
    return selected


@torch.inference_mode()
def evaluate(world, cfg, warm, episodes, rows):
    result = []
    for j in range(0, len(rows), 8):
        part = rows[j:j + 8]
        snapshots = [warm(world, cfg, episodes, i, t, 96) for i, t in part]
        cache, _, belief, clean, record, shapes = LOC.F.FIRST.P.stack_snaps(snapshots)
        actions = torch.tensor([int(fields(episodes[i])["actions_taken"][t - 1]) for i, t in part])[:, None]
        rewards = torch.tensor([float(fields(episodes[i])["rewards"][t - 1]) for i, t in part])
        look = torch.full((len(part), 1, 2), 4, dtype=torch.long)
        real = world.perception(torch.from_numpy(rgb(episodes, part))[:, None], look).parts()
        sampled = M.sample(world.denoiser, shapes, actions, (world.belief.memory(belief), record[:, None]),
                           look, cache, cfg, torch.Generator().manual_seed(41129 + j))
        outcomes = {}
        for kind, percept in (("factual", real), ("generated", sampled)):
            _, next_raw = world.record.scan(world.record.input(*percept[:2], look),
                                             torch.zeros(len(part), 1, dtype=torch.bool), clean)
            embed = world.belief.percept_embed(M.Percept(*percept, look), next_raw)
            h = world.outcome.features(belief[:, 0], embed[:, 0])
            lp = world.outcome.bin_logp(h)
            prob = lp.gather(-1, world.outcome.bin_of(rewards)[:, None])[:, 0].exp()
            outcomes[kind] = (prob.tolist(), (lp.argmax(-1) == world.outcome.bin_of(rewards)).tolist())
        for index, (i, t) in enumerate(part):
            result.append(dict(episode=episodes[i].key, frame=t, reward=float(rewards[index]),
                               factual_p=outcomes["factual"][0][index], factual_argmax=outcomes["factual"][1][index],
                               generated_p=outcomes["generated"][0][index], generated_argmax=outcomes["generated"][1][index]))
    return result


def main():
    torch.set_num_threads(2)
    episodes = D.load_split({"data": {"corpus": "artifacts/pacman_support_v4", "monitor_fraction": 0}})["dev"]
    cohorts = panel(episodes)
    result = {}
    for tag, load, ckpt, warm in (
            ("v4", V4.S.load, CHECKPOINT, V4.warm_short),
            ("v2", LOC.load_world, LOC.F.V2, LOC.SHORT.warm_short)):
        world, cfg = load(ckpt, DEV)
        result[tag] = {"checkpoint_sha256": T.file_sha256(ckpt), "events": {}}
        for name, rows in cohorts.items():
            out = evaluate(world, cfg, warm, episodes, rows)
            result[tag]["events"][name] = out
            print(tag, name, len(rows), sum(x["factual_argmax"] for x in out),
                  sum(x["generated_argmax"] for x in out), flush=True)
            (HERE / "reward_events.json").write_text(json.dumps(result, indent=2) + "\n")
        del world


if __name__ == "__main__":
    main()
