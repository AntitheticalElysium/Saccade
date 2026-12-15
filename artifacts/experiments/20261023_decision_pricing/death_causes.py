"""What kills the deployed agent? (2026-10-23, diagnostic; read-only, evaluation seeds 30000+).

Replays d4mj.execution.run_episode at 84524c55 exactly (same seeds, generators, sampling) for the
frozen BC prior and for the 09-03 perfect-world h16 actor, and logs the simulator state each step.
Every health decrease is attributed from the pre-step state: `zombie` if an active zombie is adjacent
(Manhattan 1) before or after the step; `arrow` if an active arrow is within 1 of the player; `lava`;
otherwise `necessity` if food, drink or (awake) energy is 0; else `other`. Run from the worktree root.
"""
import argparse, json, os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from d4mj.agent import Heads
from d4mj.checkpoint import load
from d4mj.config import Config
from d4mj.data import patchify
from d4mj.env import reset, step
from d4mj.representation import Encoder
from d4mj.transition import World, observe


def snap(s):
    pp = np.asarray(s.player_position)
    def near(mobs, r):
        m = np.asarray(mobs.mask); p = np.asarray(mobs.position)
        d = np.abs(p - pp).sum(-1)
        return int((m & (d <= r)).sum())
    return dict(h=int(s.player_health), f=int(s.player_food), d=int(s.player_drink), e=int(s.player_energy),
                sleep=bool(s.is_sleeping), light=float(s.light_level), z1=near(s.zombies, 1), z4=near(s.zombies, 4),
                a1=near(s.arrows, 1), sk4=near(s.skeletons, 4))


def cause(pre, post, lava):
    if lava: return "lava"
    if pre["z1"] or post["z1"]: return "zombie"
    if pre["a1"] or post["a1"]: return "arrow"
    if pre["f"] == 0 or pre["d"] == 0 or (pre["e"] == 0 and not pre["sleep"]): return "necessity"
    return "other"


def episode(world, encoder, heads, seed, config, limit=10000):
    from craftax.craftax_classic.constants import BlockType
    device = config.device
    rng = torch.Generator(device=device).manual_seed(seed + 2**21)
    policy_rng = torch.Generator(device=device).manual_seed(seed + 2**20)
    observation, env_state = reset(seed)
    state = None
    action = torch.full((1, 1), config.n_actions, dtype=torch.long, device=device)
    losses, trace = [], []
    with torch.no_grad():
        for index in range(limit):
            patches = patchify(observation[None, None], config.patch).to(device)
            state, agent = observe(world, encoder, state, action, patches, rng, config)
            logits = heads(agent)["policy"][:, -1, 0]
            choice = int(torch.multinomial(logits.softmax(-1), 1, generator=policy_rng))
            pre = snap(env_state)
            observation, env_state, reward, terminated, truncated = step(env_state, choice, seed + index + 1)
            post = snap(env_state)
            pp = np.asarray(env_state.player_position)
            lava = bool(env_state.map[pp[0], pp[1]] == BlockType.LAVA.value)
            if post["h"] < pre["h"] or (terminated and lava):
                losses.append(dict(t=index + 1, dh=post["h"] - pre["h"], cause=cause(pre, post, lava), **{k: pre[k] for k in ("f", "d", "e", "sleep", "light")}))
            if index % 10 == 0 or terminated:
                trace.append(dict(t=index + 1, **post))
            action = torch.full((1, 1), choice, dtype=torch.long, device=device)
            if terminated or truncated:
                return dict(seed=seed, steps=index + 1, terminated=bool(terminated), reward=float(reward), losses=losses, trace=trace, final=post, lava=lava)
    return dict(seed=seed, steps=limit, terminated=False, losses=losses, trace=trace, final=post, lava=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1a", type=Path, required=True)
    ap.add_argument("--encoder-report", type=Path, required=True)
    ap.add_argument("--phase2", type=Path, required=True)
    ap.add_argument("--actor", type=Path, required=True, help="oracle progress.pt holding actor heads")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    base = replace(Config(), n_latents=64)
    cc = replace(base, transition="direct", time_mixer="attention")
    saved = json.loads(a.encoder_report.read_text())
    encoder = Encoder(base).to(cc.device); world = World(cc).to(cc.device); prior = Heads(cc).to(cc.device)
    load(a.phase1a, replace(base, batch=saved["batch"], seed=saved["seed"]), part0=encoder)
    load(a.phase2, cc, part0=world, part1=prior)
    actor = Heads(cc).to(cc.device); actor.load_state_dict(torch.load(a.actor, weights_only=False)["heads"])
    for m in (encoder, world, prior, actor): m.eval()
    out = {}
    for name, heads in (("bc", prior), ("actor_h16", actor)):
        rows = []
        for seed in range(30000, 30000 + a.episodes):
            rows.append(episode(world, encoder, heads, seed, cc))
            print(name, seed, rows[-1]["steps"], [l["cause"] for l in rows[-1]["losses"]][-3:], flush=True)
        out[name] = rows
    a.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
