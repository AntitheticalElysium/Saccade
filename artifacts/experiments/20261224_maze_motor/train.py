"""The motor learns the teacher's next command, from recorded games asked again and from its own (DESIGN.md sections 3 and 7). The world and its eye are frozen.

    PYTHONPATH=.:../20261222_maze_3d MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -P train.py NAME SEED [--updates N] [--out DIR]
        -> OUT/NAME/ckpt.pt, log.jsonl, games/ (its own games)

A round: `own_games.every` updates, then it plays `own_games.games` fresh mazes, which join its lessons. It plays before the first update too: an untrained
motor's clumsy games are lessons in getting unstuck. A crash resumes from the last round: the motor, its optimizer and its games are kept, the streams
start on other mazes.
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import lessons as L
from motor import Motor
from play import play, reading
from world import DEV, World

HERE = Path(__file__).resolve().parent


def tensors(c):
    return {k: torch.as_tensor(v, device=DEV) for k, v in c.items()}


def goals(world, c, depths):
    """The look of what is asked at each new frame [B, S, 16]."""
    colours = c["felt"][:, world.P:, -3:]
    each, at = colours.flatten(0, 1).unique(dim=0, return_inverse=True)
    return world.picture(each, depths)[at].unflatten(0, colours.shape[:2])


@torch.no_grad()
def spread(world, motor, games, facts, steps):
    """How looks and situations are spread over the monitor games (Motor's buffers), before any lesson."""
    streams = L.Lessons(games, facts, 16, world.P, 0, True)
    s, looks, states = world.begin(16, 1001 + steps), [], []
    for _ in range(1000 // steps):
        for _, _, seen, store in world.lessons(tensors(streams.next(steps)), s, 4):
            looks.append(store.look[:, store.t - steps:store.t, ::9].flatten(0, 2).float()), states.append(seen.after.flatten(0, 1))
    for k, x in (("look", torch.cat(looks)), ("belief", torch.cat(states))):
        getattr(motor, f"{k}_mean").copy_(x.mean(0)), getattr(motor, f"{k}_std").copy_(x.std(0).clamp(min=1e-3))


class Course:
    """Two sets of streams, recorded games and its own, through the world as one batch: what each carries, and one update's lessons."""

    def __init__(self, cfg, world, sets, steps):
        self.cfg, self.world, self.sets, self.steps, l = cfg, world, sets, steps, cfg["lessons"]
        self.n, self.at_once = sum(len(s.cur) for s in sets), l["rows_at_once"]
        self.state = world.begin(self.n, 1001 + steps + max(world.P, steps))
        self.past = {}                                                   # the motor's own last frames, for each few streams

    def __call__(self, motor, learn=True):
        """The next chunk of every stream. learn: its gradient is added to the motor's. -> the loss per lesson, whether it was right, and the chunk's facts."""
        P, chunks, out = self.world.P, [q.next(self.steps) for q in self.sets], []
        c = tensors({k: np.concatenate([q[k] for q in chunks]) for k in chunks[0]})
        lessons = int((c["teach"][:, P:] < L.NONE).sum())
        for a, few, seen, store in self.world.lessons(c, self.state, self.at_once):
            with torch.set_grad_enabled(learn):
                logits, guess, self.past[a] = motor(seen, store, goals(self.world, few, self.cfg["motor"]["goal_depths"]), self.past.get(a, (None, None)))
                teach = few["teach"][:, P:]
                loss = F.cross_entropy(logits.flatten(0, 1), teach.flatten(), ignore_index=L.NONE, reduction="none")
                if learn:
                    (loss.sum() / max(lessons, 1)).backward()
            out.append((loss.detach().view_as(teach), logits.argmax(-1) == teach, guess.argmax(-1) == teach))
        look = iter(c["fixation"][:, -P:].tolist())
        for q in self.sets:                                              # the frames kept as context keep their looks
            q.hist = [[(*r[:3], *xy) for r, xy in zip(h, next(look), strict=True)] for h in q.hist]
        return [torch.cat(q) for q in zip(*out)], {k: v[:, P:] for k, v in c.items() if k in ("teach", "known", "shown")}


def tell(readings):
    """Lessons read together: the loss, and how often it does as the teacher, by what the lesson needs. Recorded and own games apart when both are there."""
    (loss, right, guess), f = [torch.cat(q) for q in zip(*(r[0] for r in readings))], {k: torch.cat([r[1][k] for r in readings]) for k in readings[0][1]}
    on = f["teach"] < L.NONE
    kinds = {"in view": f["shown"] > 0, "must remember the thing": (f["known"] > 0) & (f["shown"] == 0), "explores": f["known"] == 0}
    mean = lambda x, m: float(x[m].float().mean()) if m.any() else None
    return {"lessons": int(on.sum()), "nats": mean(loss, on), "like the teacher": mean(right, on), "its first guess": mean(guess, on), **{k: mean(right, on & m) for k, m in kinds.items()}}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name"), a.add_argument("seed", type=int), a.add_argument("--updates", type=int), a.add_argument("--out", default=str(L.OUT))
    a = a.parse_args()
    cfg, out = yaml.safe_load((HERE / "motor.yaml").read_text()), Path(a.out) / a.name
    o, l, g, updates = cfg["optimizer"], cfg["lessons"], cfg["own_games"], a.updates or cfg["optimizer"]["updates"]
    depths, own = cfg["motor"]["goal_depths"], round(l["streams"] * l["own_share"])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    world = World(cfg["world"]["checkpoint"], a.seed)
    motor = Motor(cfg, world.cfg).to(DEV)
    opt = torch.optim.AdamW(motor.parameters(), o["lr"], tuple(o["betas"]), weight_decay=o["weight_decay"])
    warm = o["warmup"] * updates
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min((u + 1) / warm, 0.5 + 0.5 * math.cos(math.pi * min(1, max(0, u - warm) / (updates - warm)))))
    recorded, facts = L.recorded(world.cfg, "train")
    monitor = L.recorded(world.cfg, "monitor")[0]
    ck = torch.load(out / "ckpt.pt", map_location="cpu", weights_only=False) if (out / "ckpt.pt").exists() else None
    if ck:
        assert ck["cfg"] == cfg and ck["seed"] == a.seed, "another motor lives here"
        motor.load_state_dict(ck["motor"]), opt.load_state_dict(ck["opt"]), plan.load_state_dict(ck["plan"])
    else:
        spread(world, motor, monitor, facts, l["steps"])
    assert (motor.belief_std != 1).all() and (motor.look_std != 1).all(), "the motor doesn't know how looks and situations are spread"
    done, mine = (ck["update"], ck["games"]) if ck else (0, [])
    log = (out / "log.jsonl").open("a")

    def write(**row):
        log.write(json.dumps(row) + "\n"), log.flush()
        print(json.dumps(row), flush=True)

    def round_(k):
        """It plays; its games join the lessons."""
        tic, first = time.time(), g["first_seed"] + 100_000 * a.seed + k * g["games"]
        rows = play(world, motor, depths, [((9, 15)[i % 2], first + i) for i in range(g["games"])], g["steps"], drawn=True)
        read = reading(rows)
        write(update=done, round=k, played={f"{size}x{size}": {q: float(np.mean([r[q] for r in read[i::2]])) for q in ("score", "like_teacher", "squares")} for i, size in enumerate((9, 15))},
              seconds=time.time() - tic)
        return L.keep(rows, out / f"games/{k:04d}")

    if not mine:
        mine = round_(0)
    sets = [L.Lessons(recorded, facts, l["streams"] - own, world.P, a.seed + done, True), L.Lessons([e for e, _ in mine], {e.key: f for e, f in mine}, own, world.P, a.seed + done, False)]
    course, tic, news = Course(cfg, world, sets, l["steps"]), time.time(), []
    while done < updates:
        opt.zero_grad(set_to_none=True)
        news.append(course(motor))
        norm = torch.nn.utils.clip_grad_norm_(motor.parameters(), o["grad_clip"], error_if_nonfinite=True)
        opt.step(), plan.step()
        done += 1
        if done % 25 == 0:
            half = lambda i: [([x[i] for x in q], {k: v[i] for k, v in f.items()}) for q, f in news]
            write(update=done, recorded=tell(half(slice(0, l["streams"] - own))), own=tell(half(slice(l["streams"] - own, None))), norm=float(norm), lr=plan.get_last_lr()[0],
                  seconds_per_update=(time.time() - tic) / len(news), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            tic, news = time.time(), []
        if done % g["every"] == 0 or done == updates:
            for e, f in round_(done // g["every"]) if done < updates else []:
                mine.append((e, f)), sets[1].add(e, f)
            new = out / "ckpt.partial"
            torch.save(dict(motor=motor.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), update=done, games=mine, cfg=cfg, seed=a.seed), new)
            new.replace(out / "ckpt.pt")
            if done % (updates // 4) < g["every"] or done == updates:
                exam = Course(cfg, world, [L.Lessons(monitor, facts, l["streams"], world.P, 0, True)], l["steps"])
                write(update=done, monitor=tell([exam(motor, learn=False) for _ in range(math.ceil(len(monitor) / l["streams"]) * 1001 // l["steps"])]))
                del exam
            tic = time.time()


if __name__ == "__main__":
    main()
