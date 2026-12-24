"""The motors play: the first 1,000 steps of the large mazes that the scripted players played (20261224_maze_score, seeds 9,000,000 on).

    PYTHONPATH=../20261222_maze_3d python -P play.py ARM-SEED [ARM-SEED ...]      # -> OUT/ARM-SEED-play.json. A name may end in /64: its memory is cut to 64 steps;
                                                                                  # /other: it is always asked for the wrong thing; /drawn: its commands
                                                                                  # are drawn from its distribution, not the likeliest
The commands are the likeliest ones: drawn, "left 45%, right 50%" turns to and fro on the spot (the first runs, kept as *-drawn). The motor sees what it saw in training: the frozen eye's codes, its depth, its pose.
"""
import json, os, subprocess, sys, tempfile, time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "20261222_maze_3d")]
import motor as Q
from saccade import model as M

MAZES, WORKERS, STEPS = 8, 4, int(os.environ.get("STEPS", 1000))      # eight at a time: a maze takes 0.85 GB
FOCAL, at = 32 / np.tan(np.radians(40)), 7 * np.arange(9) + 3
RAY = np.stack([(np.tile(at, 9) + .5 - 32) / FOCAL, -(np.repeat(at, 9) + .5 - 32) / FOCAL, -np.ones(81)], 1)


class Live(Q.Mazes):
    """The same store as in training, filled as the game goes."""

    def __init__(self, colours, picture):
        n, z = len(colours), lambda *s, t=torch.float32: torch.zeros(s, device=Q.DEV, dtype=t)
        self.name, self.colours, self.picture = torch.arange(n), colours, picture
        self.p, self.x, self.d = z(n, STEPS, 81, 16, t=torch.int8), z(n, STEPS, 81, 3, t=torch.float16), z(n, STEPS, 81, t=torch.float16)
        self.cam, self.ahead, self.action = z(n, STEPS, 2), z(n, STEPS, 2), z(n, STEPS, t=torch.uint8)
        self.mean, self.std = (torch.load(Q.OUT / "scale.pt")[k].to(Q.DEV) for k in ("mean", "std"))


@torch.no_grad()
def play(name, eye, start, seed=0):
    base, _, how = name.partition("/")
    ck = torch.load(Q.OUT / f"{base}.pt")
    net = Q.Motor(ck["arm"]).to(Q.DEV).eval()
    net.load_state_dict(ck["model"])
    gen = torch.Generator(Q.DEV).manual_seed(seed)
    path = tempfile.mktemp(prefix="maze-", dir=os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2")
    with Listener(path, "AF_UNIX", backlog=WORKERS) as door:
        jobs = [subprocess.Popen([str(Path.home() / ".cache/sims/memory-maze-venv/bin/python"), str(HERE / "sim.py"), path, *map(str, range(start + w, start + MAZES, WORKERS))],
                                 env=env, stderr=subprocess.DEVNULL) for w in range(WORKERS)]
        lines = [door.accept() for _ in jobs]
    first = [l.recv() for l in lines]
    ids = sum([a for a, _ in first], [])
    colours = torch.from_numpy(np.concatenate([np.frombuffer(b, np.float32).reshape(-1, 6, 3) for _, b in first]).copy())
    f = torch.zeros(MAZES, 6, 4, 63, 63, 4, dtype=torch.uint8)
    f[..., :3] = (colours * 255).round().clamp(0, 255).to(torch.uint8)[:, :, None, None, None]
    f[..., 3] = torch.tensor([90, 110, 130, 150], dtype=torch.uint8)[:, None, None]
    z = Live(colours.to(Q.DEV), eye.periphery(f.to(Q.DEV))[0].float().mean((2, 3)))
    m, paid, like = torch.arange(MAZES, device=Q.DEV), [], []
    for t in range(STEPS):
        rows = sum([l.recv() for l in lines], [])
        image, depth, cam, rot = (np.stack([np.frombuffer(r[i], k).reshape(s) for r in rows]) for i, k, s in
                                  ((0, np.uint8, (63, 63, 4)), (1, np.float32, 81), (2, np.float64, 3), (3, np.float64, (3, 3))))
        paid.append([r[5] for r in rows])
        x = cam[:, None] + np.einsum("tij,cj,tc->tci", rot, RAY, depth.astype(float))
        z.p[:, t] = eye.periphery(torch.from_numpy(image).to(Q.DEV))[0].float().mul(1 / Q.SCALE).round().clamp(-127, 127).to(torch.int8)
        z.x[:, t] = torch.from_numpy(np.where(depth[..., None] < 95, x, np.nan)).to(z.x)
        z.d[:, t], z.cam[:, t], z.ahead[:, t] = (torch.from_numpy(v).to(z.cam) for v in (depth, cam[:, :2], -rot[:, :2, 2]))
        goal = torch.tensor([r[4] for r in rows], device=Q.DEV)
        logits, *_ = Q.run(net, z, m, torch.full_like(m, t), (goal + (how == "other")) % 6, every=True, since=64 if how == "64" else None)
        a = torch.multinomial(logits.softmax(-1), 1, generator=gen)[:, 0] if how == "drawn" else logits.argmax(-1)
        z.action[:, t] = a.to(torch.uint8)
        a = a.tolist()
        like.append([(np.nan if r[6] == 6 else r[6] == c, r[7]) for r, c in zip(rows, a)])
        for l, (k, _) in zip(lines, first):
            l.send(a[:len(k)])
            a = a[len(k):]
    rows = sum([l.recv() for l in lines], [])
    paid.append([r[5] for r in rows])
    for l in lines:
        l.send(None)
    for j in jobs:
        j.wait()
    path = (z.cam[:, 1:] - z.cam[:, :-1]).norm(dim=-1).sum(1).tolist()
    rooms = [len(np.unique((c // 2).astype(int), axis=0)) for c in z.cam.cpu().numpy()]     # 2 m squares stood in
    np.savez_compressed(Q.OUT / f"{name.replace('/', '-')}-path-{start}.npz", ids=ids, cam=z.cam.cpu().numpy(), ahead=z.ahead.cpu().numpy(), action=z.action.cpu().numpy(), like=np.array(like, float), paid=np.array(paid))
    return {str(k): v for k, v in zip(ids, zip(np.sum(paid, 0).tolist(), path, rooms, np.nanmean(np.array(like, float)[..., 0], 0).tolist()))}


if __name__ == "__main__":
    ck = torch.load(HERE.parents[2] / "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
    eye = M.Perception(ck["cfg"])
    eye.load_state_dict({k[11:]: v for k, v in ck["model"].items() if k.startswith("perception.")})
    eye.to(Q.DEV).eval()
    while subprocess.run("systemctl --user is-active -q teacher-collect", shell=True).returncode == 0:      # both at once would need too much memory
        time.sleep(5)
    for name in sys.argv[1:]:
        tic, score, out = time.time(), {}, Q.OUT / f"{name.replace('/', '-')}-play.json"
        if out.exists():
            continue
        for start in range(0, int(os.environ.get("MAZES", 24)), MAZES):
            score |= play(name, eye, start)
        out.write_text(json.dumps(score))
        s, path, rooms, like = np.array(list(score.values())).T
        b = np.random.default_rng(0).integers(len(s), size=(10000, len(s)))
        print(f"{name:18s} {s.mean():5.1f} [{np.percentile(s[b].mean(1), 2.5):.1f}, {np.percentile(s[b].mean(1), 97.5):.1f}] in the first {STEPS} steps of {len(s)} large mazes; worst {s.min():.0f}, best {s.max():.0f}; {path.mean():.0f} m walked over {rooms.mean():.0f} squares; like the teacher in {100 * like.mean():.0f}% of its own moments  ({time.time() - tic:.0f} s)", flush=True)
