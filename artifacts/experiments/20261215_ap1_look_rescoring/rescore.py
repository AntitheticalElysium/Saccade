"""Does AP1's held-out G1 rise at checkpoint 3 reflect a world fitted to the served eye's looks, or a degradation?

AP1 world 1's checkpoint monitor scores 2,000 held-out windows with uniform looks. From checkpoint 2 to 3 it rose
0.00201 -> 0.00213 while training-batch G1 fell (P1.5 fell 0.00289 -> 0.00233 over the same frames). Since the
20% release, training sees 80% served looks: 18% of all training looks fall on the window centred on the player,
row 3, column 4 of Craftax's 7 x 9 view (OBS_DIM). Uniform looks would put 2% there. The HUD windows get 0.4-1%.

This script rescores each world checkpoint on the canonical monitor (saccade.train.monitor: same windows, noise,
levels and memory) under three look tapes:
  uniform  the monitor's own fixed draws. This must reproduce the logged reading (parity).
  own      that checkpoint's served eye acting causally on its own world over each whole episode. This uses S1's
           acquisition (saccade.eval.ap1.Evaluation.acquire) at inference share 1.0.
  shared   the last checkpoint's own tape, so every world is scored on identical looks.
Each window's per-level loss is kept. Every reading is also split by where the target frame looks: the player
window, the HUD windows (centre rows 6-7, which include the two inventory rows) and the rest.

Reading it:
  - World fitted to the eye's looks: G1 under the shared tape falls from checkpoint 2 to 3 while uniform rises,
    and the uniform rise sits in windows the eye now rarely trains on (the HUD).
  - Degradation: G1 under the shared tape rises as well.

GPU: run only while AP1 is paused or finished; it refuses with under 4.5 GiB free. saccade/ is imported, never edited.
Usage: .venv/bin/python artifacts/experiments/20261215_ap1_look_rescoring/rescore.py [--windows N] CKPT [CKPT ...]
(checkpoints in training order; the last one's tape is the shared tape). Readings: run/rescore.json, tapes: run/.
"""
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

for key, value in (("MAMBA_DETERMINISTIC", "1"), ("JAX_PLATFORMS", "cpu"),
                   ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")):   # the run's environment (launch.sh)
    os.environ.setdefault(key, value)

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from saccade import data as D, model as M, train as T   # noqa: E402
from saccade.eval import ap1, s1                         # noqa: E402

OUT = Path(__file__).resolve().parent / "run"
DEV = torch.device("cuda")
PLAYER = (3 - 1) * 7 + (4 - 1)                           # the window centred on the player (Craftax OBS_DIM (7, 9))
HUD = 5 * 7                                              # windows from centre row 6 on reach the inventory rows
SEED = 1215                                              # the eye's acquisition draws


@contextmanager
def patched(module, name, value):
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def targets(cfg, episodes, n):
    """The monitor's windows (episode, target frame) in its scoring order (saccade.train._monitor)."""
    m = cfg["p1"]["monitor"]
    lengths = np.array([ep.T for ep in episodes])
    picks = np.random.default_rng(m["fixed_noise_seed"]).choice(int(lengths.sum()), n, replace=False)
    off = np.r_[0, np.cumsum(lengths)]
    ep_of = np.searchsorted(off, picks, side="right") - 1
    return [(int(i), int(t)) for i in np.unique(ep_of) for t in (picks[ep_of == i] - off[i] + 1).tolist()]


def window(fix):
    return (int(fix[0]) - 1) * 7 + int(fix[1]) - 1


def acquire(ck, model, episodes):
    """The served eye's look tape over every monitor episode, from reset: S1's acquisition, unchanged."""
    # smoke=True skips only the source-digest check: since 12-16 saccade/model.py carries the bit-identical route
    # (20261216_s1_replay_speed); the uniform arm's 1e-4 parity with the logged monitor is the identity check.
    ev = ap1.Evaluation(ck, OUT / "unused", True, DEV)
    with patched(s1, "episodes", lambda L: episodes):
        return ev.acquire(model, {"ep_T": np.array([ep.T for ep in episodes])}, SEED)


def score(model, cfg, episodes, n, tape=None):
    """The canonical monitor under a look tape (None: its own uniform draws), with every window's per-level loss."""
    rows, loss = [], M.shortcut_loss
    seed = cfg["p1"]["monitor"]["fixed_fixation_seed"]

    def keep(*a, **k):
        out = loss(*a, **k)
        rows.append(out[:, -1].float().cpu())
        return out

    def look(rng, shape):
        s, i, t = rng.bit_generator.seed_seq.entropy                    # the monitor seeds each draw [seed, episode, t]
        assert s == seed and shape == ()
        return tape[i][t]

    with patched(M, "shortcut_loss", keep), patched(D, "fixation_prior", D.fixation_prior if tape is None else look):
        mon = T.monitor(model, cfg, episodes, n)
    L = torch.stack(rows).numpy()
    assert len(L) == n and abs(float(L.mean()) - mon["g1"]) <= 1e-6 * mon["g1"], "per-window capture misaligned"
    return mon, L


def reading(cfg, episodes, n, mon, L, tape):
    seed = cfg["p1"]["monitor"]["fixed_fixation_seed"]
    fix = [tape[i][t] if tape is not None else D.fixation_prior(np.random.default_rng([seed, i, t]), ())
           for i, t in targets(cfg, episodes, n)]
    w = np.array([window(f) for f in fix])
    split = {"player": w == PLAYER, "hud": w >= HUD, "rest": (w != PLAYER) & (w < HUD)}
    out = {"g1": mon["g1"], "g1_by_level": mon["g1_by_level"],
           "by_target_look": {k: {"windows": int(s.sum()), "g1": float(L[s].mean()) if s.any() else None,
                                  "g1_by_level": L[s].mean(0).tolist() if s.any() else None} for k, s in split.items()}}
    if tape is not None:
        every = np.concatenate([[window(f) for f in tape[i]] for i in range(len(episodes))])
        p = np.bincount(every, minlength=49) / len(every)
        nz = p[p > 0]
        out["tape"] = {"entropy_bits": float(-(nz * np.log2(nz)).sum()), "player_share": float(p[PLAYER]),
                       "hud_share": float(p[HUD:].sum()), "frames": int(len(every))}
    return out


def logged(path, number):
    for line in (path.parent / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("checkpoint") == number and "monitor" in r:
            return r["monitor"]["g1"]
    return None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("checkpoints", nargs="+", type=Path)
    a.add_argument("--windows", type=int, help="fewer windows for a smoke (no parity: a different draw)")
    a.add_argument("--out", default="rescore.json", help="result file under run/ (keep earlier readings)")
    args = a.parse_args()
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    if free < 4.5:
        raise SystemExit(f"{free:.1f} GiB GPU free: pause or finish AP1 first")
    cfg = T.load_cfg()
    n = args.windows or cfg["p1"]["monitor"]["windows"]
    episodes = D.load_split(cfg)["monitor"]
    OUT.mkdir(exist_ok=True)
    result, tapes, models = {"windows": n, "seed": SEED, "checkpoints": {}}, {}, {}
    started = time.monotonic()
    for path in args.checkpoints:                                       # each world: parity, then its own eye's tape
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["cfg"] != cfg:
            raise ValueError(f"{path} was trained on a different recipe")
        number = ck["state"]["next_ckpt"] - 1
        model = M.M0(cfg).to(DEV)
        model.load_state_dict(ck["model"])
        model.eval()
        eye = ck["fixation_controller"]
        if not eye["served_version"]:
            raise ValueError(f"{path} serves no eye")
        entry = result["checkpoints"][path.name] = {"checkpoint": number, "frames": ck["state"]["frames"],
                                                    "served_version": eye["served_version"]}
        mon, L = score(model, cfg, episodes, n)
        entry["uniform"] = reading(cfg, episodes, n, mon, L, None)
        entry["uniform"]["logged_g1"] = log = logged(path, number)
        if args.windows is None and (log is None or abs(mon["g1"] - log) > 1e-4 * log):
            raise RuntimeError(f"{path.name}: monitor {mon['g1']} does not reproduce the logged {log}")
        tapes[path.name] = acquire(ck, model, episodes)
        np.savez_compressed(OUT / f"tape_{path.stem}.npz", windows=np.concatenate(
            [[window(f) for f in tp] for tp in tapes[path.name]]), lengths=[len(tp) for tp in tapes[path.name]])
        mon, L = score(model, cfg, episodes, n, tapes[path.name])
        entry["own"] = reading(cfg, episodes, n, mon, L, tapes[path.name])
        print(path.name, json.dumps({k: entry[k]["g1"] for k in ("uniform", "own")}),
              round(time.monotonic() - started), "s", flush=True)
        models[path.name] = {k: v.cpu() for k, v in model.state_dict().items()}
        del model, ck
        torch.cuda.empty_cache()
    last = args.checkpoints[-1].name
    result["shared_tape"] = last
    for name, state in models.items():                                  # every earlier world on the last world's looks
        if name == last:
            result["checkpoints"][name]["shared"] = result["checkpoints"][name]["own"]
            continue
        model = M.M0(cfg).to(DEV)
        model.load_state_dict(state)
        model.eval()
        mon, L = score(model, cfg, episodes, n, tapes[last])
        result["checkpoints"][name]["shared"] = reading(cfg, episodes, n, mon, L, tapes[last])
        print(name, "shared", result["checkpoints"][name]["shared"]["g1"], round(time.monotonic() - started), "s",
              flush=True)
        del model
        torch.cuda.empty_cache()
    result["seconds"] = time.monotonic() - started
    name = args.out if args.windows is None else f"rescore_smoke_{n}.json"
    (OUT / name).write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", OUT / name, flush=True)


if __name__ == "__main__":
    main()
