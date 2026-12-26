"""What does an averaged answer lose? The maze motor's own code for memories (its weights), two remembered things of one maze, one question that weighs them equally.
Small readers, on the CPU, get either the average of the two answers or the two side by side.

    PYTHONPATH=../20261224_maze_motor:../20261222_maze_3d python -P average.py CHECKPOINT      # from this folder -> average.txt

    where are the two?                   the places themselves
    where is the one that looks so?      which place goes with which look
An entry is a sum of its parts, normalised. So the average of (red, here) and (blue, there) should hardly differ from that of (red, there) and (blue, here).
"""
import math, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
PATCHES = Path.home() / ".cache/saccade_runs/20261225_free_questions/patches.pt"


def memories():
    """Patches that show a thing, two different ones of a maze each time: looks [N, 2, 16], places from a moment of that maze [N, 2, 3 + 1], and a random age."""
    z = torch.load(PATCHES, mmap=True, weights_only=False)
    g, looks, places, split = torch.Generator().manual_seed(0), [], [], []
    judge = [i for i, n in enumerate(z["name"].tolist()) if n >= 13200]
    for i in judge:
        t, c = torch.nonzero(z["on"][i] > 0, as_tuple=True)
        what = z["on"][i][t, c]
        a, b = torch.randint(len(t), (2, 4000), generator=g)
        ok = what[a] != what[b]
        a, b = a[ok], b[ok]
        now = torch.randint(1001, (len(a),), generator=g)
        ahead, cam = z["ahead"][i][now], z["cam"][i][now]
        side = lambda k: torch.cat([z["x"][i][t[k], c[k]].float() - torch.cat([cam, torch.full((len(k), 1), 0.4)], 1), z["d"][i].reshape(1001, -1)[t[k], c[k]].float()[:, None]], 1)
        here = []
        for k in (a, b):
            x = side(k)
            here.append(torch.stack([(x[:, :2] * ahead).sum(1), ahead[:, 0] * x[:, 1] - ahead[:, 1] * x[:, 0], x[:, 2], x[:, 3]], 1))
        looks.append(torch.stack([z["p"][i][t[k], c[k]].float() * 3 / 127 for k in (a, b)], 1)), places.append(torch.stack(here, 1)), split.append(torch.full((len(a),), i))
    return torch.cat(looks), torch.cat(places), torch.cat(split)


class Code:
    def __init__(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.w, self.waves = {k: v.float() for k, v in ck["motor"].items()}, 2 * math.pi / torch.tensor(ck["cfg"]["motor"]["ask"]["waves"])

    def mlp(self, name, x):
        return F.linear(F.gelu(F.linear(x, self.w[f"{name}.0.weight"], self.w[f"{name}.0.bias"])), self.w[f"{name}.2.weight"], self.w[f"{name}.2.bias"])

    def value(self, look, place, age):
        look = F.normalize((look - self.w["look_mean"]) / self.w["look_std"], dim=-1) * 4
        angle = (place[..., :3, None] * self.waves).flatten(-2)
        x = torch.cat([angle.sin(), angle.cos(), place[..., :3] / 10, place[..., 3:].clamp(min=.05).log(), (age + 1).log()[..., None]], -1)
        e = F.layer_norm(self.mlp("what", look) + self.mlp("there", x), (128,), self.w["entry.weight"], self.w["entry.bias"])
        return F.linear(e, self.w["value.weight"])


def fit(job):
    """One small reader. -> how often it is right to 2 m on mazes it never saw."""
    torch.set_num_threads(2), torch.manual_seed(0)
    task, given, V, look, place, train = job
    x = V.flatten(1) if given == "side by side" else V.mean(1)
    x = (x - x[train].mean(0)) / x[train].std(0).clamp(min=1e-3)
    if task == "which":
        x = torch.cat([x, look[:, 0]], 1)
    goal = place[..., :2] / 10
    net = nn.Sequential(nn.Linear(x.shape[1], 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 4))
    opt, steps = torch.optim.AdamW(net.parameters(), 1e-3), 4000
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rows = torch.nonzero(train)[:, 0]

    def miss(y, g):                                                      # which: the first one's place; both: the two in either order
        y = y.unflatten(1, (2, 2))
        if task == "which":
            return (y[:, 0] - g[:, 0]).norm(dim=-1)[:, None]
        a, b = (y - g).norm(dim=-1), (y - g.flip(1)).norm(dim=-1)
        return torch.where((a.sum(1) < b.sum(1))[:, None], a, b)
    for _ in range(steps):
        i = rows[torch.randint(len(rows), (512,))]
        opt.zero_grad(), miss(net(x[i]), goal[i]).mean().backward(), opt.step(), plan.step()
    with torch.no_grad():
        m = miss(net(x[~train]), goal[~train]) * 10
    return task, given, float((m.amax(1) < 2).float().mean()), float(m.median())


def main():
    code = Code(sys.argv[1])
    look, place, maze = memories()
    age = torch.rand(len(look), 2).mul(6).exp()
    with torch.no_grad():
        V, swapped = code.value(look, place, age), code.value(look.flip(1), place, age)
        gap = lambda a, b: float((a - b).norm(dim=-1).median())
        A, B, other = V.mean(1), swapped.mean(1), V.mean(1).roll(1, 0)
    train = maze < maze.unique()[len(maze.unique()) * 3 // 4]
    out = [f"{len(look)} pairs of things from {len(maze.unique())} mazes",
           f"two memories: exchange their looks, and their average moves by {100 * gap(A, B) / gap(A, other):.0f}% of what separates two unrelated averages (each memory alone moves by {100 * gap(V, swapped) / gap(V, V.roll(1, 0)):.0f}%)"]
    std = lambda z: (z - z.mean((0, 1))) / z.std((0, 1))
    jobs = [(t, g, V, std(look), place, train) for t in ("both", "which") for g in ("side by side", "average")]
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:         # (a forked torch hangs)
        for task, given, right, off in pool.map(fit, jobs):
            out.append(f"{'where are the two?' if task == 'both' else 'where is the one that looks so?':34s} from the {'two answers side by side' if given != 'average' else 'average':26s} right to 2 m {100 * right:.0f}%, typically {off:.1f} m off")
    print("\n".join(out)), (HERE / "average.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
