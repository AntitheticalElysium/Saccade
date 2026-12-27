"""Is the canonical motor, living by saccade/live.py, the one that Codex trained and played (20261227_aw1_refinement, `split`)? Its own weights and world, in the same 256 fresh games.

    python play.py replay            # Codex's recorded games, its commands and looks imposed: what odds does this motor give to the commands that were drawn there?
    python play.py games             # the same 256 starts, played freely: the rewards, beside Codex's

If the two motors are one, the recorded commands cost it, on average, exactly the entropy of its own odds."""
import os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path[:0] = [str(ROOT), str(ROOT / "artifacts/eda")]
import torch
from saccade import gaze_rollout as GR, live as LV, model as M, motor as MO, train as TR
from parity import name

THEIRS, H, SEED, DEV = HERE.parent / "20261227_aw1_refinement/run/main4", 256, 72261227, torch.device("cuda")


def simulator():
    import jax, replay
    jax.config.update("jax_compilation_cache_dir", str(Path.home() / ".cache/saccade_runs/20261228_canonical/jax"))
    env, params, reset, _, image = replay.env_and_render()

    def start(k):
        s = reset(k)[1]
        return s, image(s)

    def advance(k, s, a):
        _, q, r, d, _ = env.step(k, s, a, params)
        return q, image(q), r, d, q.player_position - s.player_position
    return jax, jax.jit(jax.vmap(start)), jax.jit(jax.vmap(advance))


def main(mode, lanes=64):
    TR.pin_kernels()
    jax, start, advance = simulator()
    ck = torch.load(THEIRS / "actors.pt", weights_only=False, map_location="cpu", mmap=True)
    cfg = TR.load_cfg()
    cfg["memory"]["asking"]["mamba"]["layers"] = [3]                     # (their Mamba asks once)
    m = M.M0(cfg).to(DEV).eval().requires_grad_(False)
    m.load_state_dict({name(k): v for k, v in ck["model"].items()})
    motor = MO.Motor(cfg, sum(m.denoiser.place.fields.moments.values())).to(DEV).eval().requires_grad_(False)
    motor.load_state_dict(ck["actors"]["split"])
    eye = GR.published(m, ck["fixation_controller"], cfg)
    theirs = [np.load(THEIRS / f"classic_16/split_predictive_{b}.npz") for b in range(16)]
    logged = {k: np.concatenate([z[k] for z in theirs]) for k in ("action", "gaze", "reward", "done", "valid")}
    centres, got, tic = M.CENTRES.to(DEV), [], time.monotonic()
    for g in range(0, 256, lanes):
        tape = np.concatenate([np.asarray(jax.random.split(jax.random.PRNGKey(SEED + b), (H + 1, 16))) for b in range(g // 16, (g + lanes) // 16)], 1)
        s, image = start(tape[0])
        agent = LV.Agent(m, cfg, motor, eye, lanes, 11 + g, capacity=H + 1)
        reward, dead, pos, out = torch.zeros(lanes, device=DEV), torch.zeros(lanes, dtype=torch.bool, device=DEV), torch.zeros(lanes, 2, dtype=torch.long, device=DEV), []
        for t in range(H):
            a = torch.as_tensor(logged["action"][g:g + lanes, t], device=DEV)
            own = {} if mode == "games" else dict(forced=a, look=centres[torch.as_tensor(logged["gaze"][g:g + lanes, t], device=DEV)])
            act, logits, _ = agent.step(torch.as_tensor(np.array(image), device=DEV), reward, dead, pos, **own)
            p = logits.log_softmax(-1)
            s, image, r, d, move = advance(tape[t + 1], s, act.cpu().numpy().astype(np.int32))
            out.append((-p.gather(1, a[:, None])[:, 0].cpu().numpy(), -(p.exp() * p).sum(-1).cpu().numpy(), np.array(r), np.array(d)))
            reward, dead = torch.as_tensor(np.array(r), device=DEV).float(), torch.as_tensor(np.array(d), device=DEV)
            pos = pos + torch.as_tensor(np.array(move), device=DEV)
        got.append([np.stack(z, 1) for z in zip(*out)])
        print(g + lanes, "games", round(time.monotonic() - tic, 1), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GiB", flush=True)
    cost, entropy, r, d = (np.concatenate(z) for z in zip(*got))
    boot = lambda x: np.quantile(np.random.default_rng(0).choice(x, (4000, len(x))).mean(1), [.025, .975]).round(3)
    old = (logged["reward"] * logged["valid"]).sum(1)
    if mode == "replay":
        v = logged["valid"]
        assert np.array_equal(r[v], logged["reward"][v]) and np.array_equal(d[v], logged["done"][v]), "not the same games"
        n, gap = v.sum(1), ((cost - entropy) * v).sum(1)
        ratio = lambda i: gap[i].sum() / n[i].sum()
        some = np.random.default_rng(0).integers(256, size=(4000, 256))
        print(f"{v.sum()} recorded commands: they cost {cost[v].mean():.4f} nats, its own entropy is {entropy[v].mean():.4f}; difference {ratio(np.arange(256)):+.4f} {np.quantile([ratio(i) for i in some], [.025, .975]).round(4)}")
        return
    alive = np.cumsum(d, 1) - d == 0
    new = (r * alive).sum(1)
    print(f"rewards per game: {new.mean():.2f} {boot(new)}; Codex's player, the same starts: {old.mean():.2f} {boot(old)}; paired difference {(new - old).mean():+.2f} {boot(new - old)}; steps lived {alive.sum(1).mean():.0f} and {logged['valid'].sum(1).mean():.0f}")
    np.savez_compressed(HERE / "run/games.npz", reward=r, done=d)


if __name__ == "__main__":
    (HERE / "run").mkdir(exist_ok=True)
    main(sys.argv[1])
