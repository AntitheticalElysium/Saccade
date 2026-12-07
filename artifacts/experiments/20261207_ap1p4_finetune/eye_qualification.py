"""Compare the next gaze rung with uniform acquisition on paired held-out histories."""
import json
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from saccade import chooser as C, data as D, model as M, predictive_eye as PE
from saccade.gaze_credit import Credit

# One-sided 95% lower bounds must allow at most a 1% geometric-likelihood loss
# on reward and continuation. Visual scores are per RGB scalar.
OUTCOME_MARGIN = float(-np.log(.99))
VISUAL_MARGIN = .0002
SEED = 271207
CHUNKS = 16


def paired_lower(values, episodes, mask):
    valid = values[mask]
    games = episodes[mask]
    ids, inverse = np.unique(games, return_inverse=True)
    if len(ids) < 2:
        return None
    sums = np.bincount(inverse, weights=valid, minlength=len(ids))
    counts = np.bincount(inverse, minlength=len(ids))
    draws = np.random.default_rng(SEED).integers(len(ids), size=(4000, len(ids)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return dict(mean=float(valid.mean()), lower=float(np.quantile(boot, .05)), games=len(ids), rows=len(valid))


@torch.no_grad()
def acquired_scores(model, controller, episodes, arm, fraction):
    """Replay the same actions twice with independently acquired crops and preserved histories."""
    cfg, device = controller.cfg, controller.device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    prefix, lanes = cfg["data"]["context_prefix"], cfg["data"]["streams"]
    steps = 64
    streams = D.Streams(episodes, lanes, prefix, SEED, D.frame_offsets(episodes))
    histories = [dict(carry=model.belief.initial(lanes, device),
                      belief=torch.zeros(lanes, prefix + 1, cfg["belief"]["width"], device=device),
                      record=arm.initial(model, lanes, prefix, device), prefix=None) for _ in range(2)]
    source_head = deepcopy(controller.published.state_dict())
    source_mix = controller.mixture.clone()
    seen = []
    try:
        controller.published.load_state_dict(controller.candidate.state_dict())
        for idx in range(CHUNKS):
            factual = streams.next(steps)
            data = {k: torch.as_tensor(factual[k], device=device)
                    for k in ("frames", "prev_action", "first", "valid", "reward", "terminated", "action")}
            rand = torch.Generator(device=device).manual_seed(SEED + idx * 31)
            u = torch.rand((lanes, steps), generator=rand, device=device, dtype=torch.float64)
            new_picks = []
            for pos, state in enumerate(histories):
                controller.mixture.fill_(fraction if pos else 0.)
                empty = Credit(factual, np.empty((0, 2), np.int64), 0, device)
                choice, _ = controller.rollout(data, prefix, state["carry"], state["belief"], state["record"], u,
                                               cfg["edm"]["shortcut"]["context_signal"], SEED + idx * 31 + 1, empty)
                new_picks.append(C.CENTRES[choice.cpu().numpy()].numpy())

            del data
            reward, term = [], []
            for pos, state in enumerate(histories):
                chunk = dict(factual)
                fix = factual["fixation"].copy()
                if state["prefix"] is not None:
                    fix[:, :prefix] = state["prefix"]
                fix[:, prefix:] = new_picks[pos]
                state["prefix"] = fix[:, -prefix:].copy()
                chunk["fixation"] = fix
                rr, done = [], []
                for rows in np.array_split(np.arange(lanes), cfg["data"]["accumulate_at_64"]):
                    lp, cl = [], []
                    reward_logp, cont_logit = model.outcome.reward_logp, model.outcome.cont_logit

                    def save_reward(h, r):
                        result = reward_logp(h, r)
                        lp.append(result.float().cpu().numpy())
                        return result

                    def save_cont(h, r):
                        result = cont_logit(h, r)
                        cl.append(result.float().cpu())
                        return result

                    small = D.select(chunk, rows)
                    with torch.random.fork_rng(devices=devices), \
                            patch.multiple(model.outcome, reward_logp=save_reward, cont_logit=save_cont):
                        torch.manual_seed(SEED + idx * 257 + int(rows[0]))
                        out = arm.p1_losses(model, small, M.carry_rows(state["carry"], rows), state["belief"][rows],
                                            None, cfg, np.zeros(len(rows), bool), 10 ** 9, None,
                                            {k: v[rows] for k, v in state["record"].items()}, caer=False)
                    M.carry_put(state["carry"], rows, out[1])
                    state["belief"][rows] = out[2]
                    for k, v in out[3].items():
                        state["record"][k][rows] = v
                    del out
                    ok = small["valid"][:, prefix:] & ~small["first"][:, prefix:]
                    alive = torch.from_numpy(~small["terminated"][:, prefix:][ok]).float()
                    # The second path scores the forecast before the current glimpse arrives.
                    assert len(lp) == 2 and len(cl) == 2
                    rr.append(lp[1])
                    done.append(-F.binary_cross_entropy_with_logits(cl[1], alive, reduction="none").numpy())
                reward.append(np.concatenate(rr))
                term.append(np.concatenate(done))
            ok = factual["valid"][:, prefix:] & ~factual["first"][:, prefix:]
            seen.append((reward[1] - reward[0], term[1] - term[0], factual["episode"][:, prefix:][ok],
                         factual["reward"][:, prefix:][ok] != 0, factual["terminated"][:, prefix:][ok]))
    finally:
        controller.published.load_state_dict(source_head)
        controller.mixture.copy_(source_mix)
    reward, continu, games, changed, died = (np.concatenate(x) for x in zip(*seen))
    return dict(reward=paired_lower(reward, games, ~changed),
                changed_reward=paired_lower(reward, games, changed),
                continue_play=paired_lower(continu, games, ~died),
                terminal=paired_lower(continu, games, died))


@torch.no_grad()
def evaluate(model, controller, episodes, arm):
    fraction = PE.RAMP[min(controller.rung + 1, len(PE.RAMP) - 1)]
    common = arm.evaluate(model, controller, episodes)
    outcomes = acquired_scores(model, controller, episodes, arm, fraction)
    return dict(common=common, outcomes=outcomes, fraction=fraction)


@torch.no_grad()
def publish(controller, version, frames, common, outcomes, fraction):
    if (version != controller.version or not controller.initialized
            or frames < controller.settings["release_after_frames"] or frames <= controller.last_validation_frame):
        return False
    controller.last_validation_frame = int(frames)
    passed = (common["visual_lower"] >= -VISUAL_MARGIN
              and common["rare_reward_lower"] >= -OUTCOME_MARGIN
              and all(row is not None and np.isfinite(row["lower"]) and row["lower"] >= -OUTCOME_MARGIN
                      for row in outcomes.values()))
    if passed:
        controller.published.load_state_dict(controller.candidate.state_dict())
        controller.served_version = version
        controller.rung = min(controller.rung + 1, len(PE.RAMP) - 1)
        controller.mixture.fill_(PE.RAMP[controller.rung])
    result = dict(frames=frames, version=version, fraction_tested=fraction, accepted=passed,
                  rung=controller.rung, common=common, acquired=outcomes,
                  outcome_margin=OUTCOME_MARGIN, visual_margin=VISUAL_MARGIN)
    with (controller.trace.parent / "eye_qualification.jsonl").open("a") as f:
        f.write(json.dumps(result) + "\n")
    print("eye qualification", json.dumps(result), flush=True)
    return passed
