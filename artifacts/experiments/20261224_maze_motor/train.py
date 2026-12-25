"""The motor learns the teacher's next command, from recorded games asked again and from its own (DESIGN.md sections 3 and 7). The world and its eye are frozen.

    PYTHONPATH=.:../20261222_maze_3d MAMBA_DETERMINISTIC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -P train.py NAME SEED [--updates N] [--out DIR]
        -> OUT/NAME/ckpt.pt, log.jsonl, games/ (its own games)

A round: every `own_games.every` updates, a player in a process of its own (play.py) takes the motor as it is and plays `own_games.games` fresh mazes, while the
lessons go on. They join the lessons when the next round begins, however quick or slow the player was. The first round is an untrained
motor's: its clumsy games are lessons in getting unstuck. A crash resumes from the last round: the motor, its optimizer and its finished games are kept, the streams start
on other mazes, and the round under way is played again.
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

import lessons as L
from motor import Motor
from play import Player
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
    streams = L.Lessons(games, facts, 16, world.P, 0)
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
                logits, guess, self.past[a] = motor(seen, store, goals(self.world, few, self.cfg["motor"]["goal_depths"]), self.past.get(a))
                teach = few["teach"][:, P:]
                loss = F.cross_entropy(logits.flatten(0, 1), teach.flatten(), ignore_index=L.NONE, reduction="none")
                if learn:
                    (loss.sum() / max(lessons, 1)).backward()
            out.append((loss.detach().view_as(teach), logits.argmax(-1) == teach, guess.argmax(-1) == teach))
        look = iter(c["fixation"][:, -P:].tolist())
        for q in self.sets:                                              # the frames kept as context keep their looks
            q.hist = [[(*r[:3], *xy) for r, xy in zip(h, next(look), strict=True)] for h in q.hist]
        return [torch.cat(q) for q in zip(*out)], {k: v[:, P:] for k, v in c.items() if k in ("teach", "known", "shown", "own")}


def tell(readings, own=False):
    """Lessons read together, from recorded games or from its own: the loss, and how often it does as the teacher, by what the lesson needs."""
    (loss, right, guess), f = [torch.cat(q) for q in zip(*(r[0] for r in readings))], {k: torch.cat([r[1][k] for r in readings]) for k in readings[0][1]}
    on = (f["teach"] < L.NONE) & (f["own"] == own)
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
    torch.cuda.set_per_process_memory_fraction(l["gpu_share"])           # (the player has the rest)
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
    done, games = ck["update"] if ck else 0, lambda k: out / f"games/{k:04d}"
    log = (out / "log.jsonl").open("a")

    def write(**row):
        log.write(json.dumps(row) + "\n"), log.flush()
        print(json.dumps(row), flush=True)

    player = Player()

    def begin(k):
        """The motor is saved, and asked to play round k."""
        torch.save(dict(motor=motor.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), update=done, cfg=cfg, seed=a.seed), out / "ckpt.partial")
        (out / "ckpt.partial").replace(out / "ckpt.pt")
        first = g["first_seed"] + 100_000 * a.seed + k * g["games"]
        if done < updates:
            player.ask(str(out / "ckpt.pt"), [((9, 15)[i % 2], first + i) for i in range(g["games"])], g["steps"], first, str(games(k)))

    def end(k):
        """Round k's games join the lessons."""
        tic = time.time()
        read, seconds = player.answer()
        sets[1].add(L.kept(games(k)), g["reads"])
        write(update=done, round=k, played={f"{size}x{size}": {q: float(np.mean([r[q] for r in read[i::2]])) for q in ("score", "like_teacher", "squares")} for i, size in enumerate((9, 15))},
              seconds=seconds, waited=time.time() - tic)

    def exam():
        course = Course(cfg, world, [L.Lessons(monitor, facts, l["streams"], world.P, 0)], l["steps"])
        write(update=done, monitor=tell([course(motor, learn=False) for _ in range(math.ceil(len(monitor) / l["streams"]) * 1001 // l["steps"])]))

    sets = [L.Lessons(recorded, facts, n, world.P, a.seed + done + 7919 * i, spread=(0.25, 0.75)[i]) for i, n in enumerate((l["streams"] - own, own))]
    if done >= g["every"]:                                               # (after a restart: the last round's games; the ones before have had their turn)
        sets[1].add(L.kept(games(done // g["every"] - 1)), g["reads"])
    course, news, tic = Course(cfg, world, sets, l["steps"]), [], time.time()
    begin(done // g["every"])
    while done < updates:
        opt.zero_grad(set_to_none=True)
        news.append(course(motor))
        norm = torch.nn.utils.clip_grad_norm_(motor.parameters(), o["grad_clip"], error_if_nonfinite=True)
        opt.step(), plan.step()
        done += 1
        if done % 25 == 0:
            write(update=done, recorded=tell(news), own=tell(news, True), norm=float(norm), tokens_apart=float(motor.apart), lr=plan.get_last_lr()[0],
                  seconds_per_update=(time.time() - tic) / len(news), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            news, tic = [], time.time()
        if done % g["every"] == 0 or done == updates:
            end((done - 1) // g["every"]), begin(done // g["every"])
            if done % (updates // 4) < g["every"] or done == updates:
                exam()
            tic = time.time()


if __name__ == "__main__":
    main()
