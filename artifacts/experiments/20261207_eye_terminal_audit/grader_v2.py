"""Versioned evaluator-only change for the ongoing Pac-Man fine-tune."""
import importlib
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D, gaze_rollout as GR, model as M, predictive_eye as PE, train as T

from . import terminal

LEGACY = importlib.import_module("artifacts.experiments.20261207_ap1p4_finetune.continue_full")
OLD, ARM = LEGACY.Q, LEGACY.CE
IDENTITY = "shared_coin_terminal_bank_v2"


def paired_choices(head, features, mean, std, temp, fraction, draws, valid):
    """Both policies use the same uniform window when the independent mixture coin is off."""
    learned = GR.probabilities(head, features, mean, std, temp, torch.ones_like(fraction))
    count = learned.shape[-1]
    uniform, coin, conditional = draws.unbind(-1)
    reference = (uniform * count).long().clamp_max(count - 1)
    proposed = torch.searchsorted(learned.double().cumsum(-1), conditional[:, None].contiguous())
    proposed = proposed.squeeze(-1).clamp_max(count - 1)
    active = valid & (coin < fraction)
    choice = torch.where(active, proposed, reference)
    prob = (1 - fraction) / count + fraction * learned
    prob = torch.where(valid[:, None], prob, torch.full_like(prob, 1 / count))
    return choice, prob


class PairedRollout(GR.Rollout):
    """Independent eager grader path. The training controller keeps its captured graph and sampler."""

    def step(self, args, carry, base):
        raw, p, v, rst, pred, first, valid, reward, done, action, draws = args
        model = self.model
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.autocast, cache_enabled=False):
            memory = model.belief.memory((pred * (~first)[:, None])[:, None])
            features = GR.take_windows(GR.current_tokens(model.denoiser, base, memory, self.rotary), self.windows)
            with torch.autocast(self.device.type, enabled=False):
                look, prob = paired_choices(self.head, features, self.mean, self.std, self.temperature,
                                            self.mixture, draws, valid & ~first)
            fix = self.centres[look, None]
            glimpse = model.perception.sharp(M.crop(raw, fix[:, 0]))[:, None]
            embed = model.belief.percept_embed(M.Percept(p, glimpse, v, fix), rst)
            tok = model.belief.tokens(embed, reward, done, action)
            y, state = model.belief(tok, GR.reset_carry(carry, first), backend="contiguous")
        return look, prob, y[:, 1], state, features


def acquired(model, controller, episodes, fraction):
    roller = PairedRollout(model, controller.published, controller.mean, controller.std, controller.temp,
                           controller.mixture, controller.settings["record_tile"],
                           controller.cfg["p1"]["precision"] == "bf16_autocast")

    def rollout(data, pre, carry, belief, record, uniform, context, seed, audit):
        gen = torch.Generator(device=controller.device).manual_seed(seed + 248301)
        extra = torch.rand((*uniform.shape, 2), device=controller.device, dtype=torch.float64, generator=gen)
        draws = torch.cat((uniform[..., None], extra), dim=-1)
        return roller(data, pre, carry, belief, record, draws, context, seed, audit)

    with patch.object(controller, "rollout", rollout):
        result = OLD.acquired_scores(model, controller, episodes, ARM, fraction)
    return {k: v for k, v in result.items() if k != "terminal"}


def terminal_bank(model, controller, split, fraction):
    head = (controller.candidate, controller.mean, controller.std, float(controller.temp))
    outcomes = {}
    for name, limit in (("monitor", 32), ("dev", 100)):
        rows, census = terminal.terminal_sites(split[name], limit, np.random.default_rng(62124 if name == "monitor" else 62125))
        if len(rows) != limit:
            raise RuntimeError(f"The fixed {name} game-over bank has {len(rows)}/{limit} usable roots")
        roots = [terminal.Root(name, i, t, False) for i, t in rows]
        values, ids = [], []
        # Four independent games per batch, two paired draws per game.
        for j in range(0, len(roots), 4):
            group = roots[j:j + 4]
            with T.autocast(controller.device, controller.cfg):
                result = terminal.take_batch(model, controller.cfg, split, group, head,
                                             44104 + j + (32 if name == "dev" else 0), 0, "mixture",
                                             device=controller.device, learned_fraction=fraction)
            values.extend(np.mean([rep["delta"] for rep in result], axis=0))
            ids.extend(root.index for root in group)
        sample = np.asarray(values)
        outcomes[f"terminal_{name}"] = OLD.paired_lower(sample, np.asarray(ids), np.ones(len(sample), bool))
        print("dedicated terminal bank", name, census, outcomes[f"terminal_{name}"], flush=True)
    return outcomes


@torch.no_grad()
def evaluate(model, controller, episodes, split=None):
    fraction = PE.RAMP[min(controller.rung + 1, len(PE.RAMP) - 1)]
    split = D.load_split(controller.cfg) if split is None else split
    common = ARM.evaluate(model, controller, episodes)
    outcomes = acquired(model, controller, episodes, fraction)
    outcomes.update(terminal_bank(model, controller, split, fraction))
    return dict(common=common, outcomes=outcomes, fraction=fraction)
