"""Does the finished motor chain its questions, or does it only ask many? No training: its answers are withheld or its questions blinded, on held-out large mazes
that it never saw, recorded games asked again (`probe`).

    PYTHONPATH=.:../20261222_maze_3d python -P rounds.py CHECKPOINT [MAZES]      -> CHECKPOINT-rounds.npz, and the tables

`think` asks the store four times, one round per pair of layers. Withheld: a round's answers are replaced by their average over other games, so that nothing downstream
meets a value it never saw (zeros would). Every condition carries its own last thoughts, and all draw the same memories.

    all                as it is
    without 1..4       that round's answers are withheld
    without any        all four are: what its present view and Mamba do alone
    another maze's     it reads the memory of another maze
    blind              every question is formed without any answer, of this frame or of the frames before it; then all the answers are given as usual. The same
                       questions, reads and weights: only the chain is cut
    blind in the frame the same, but the thoughts of the last frames keep their answers: only the chain within a frame is cut
    another thing      it is asked for another thing (for scale: how far do the questions move when what they look for changes?)

What a moment needs is told by two scripted teachers that forget (20261225_free_questions/labels.py): the thing's place, or walls and searched squares, after 64 steps.
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import lessons as L
import recall as R
import questions as Q
import train as T
from motor import Ask, Motor
from saccade import data as D
from world import DEV, World

LABELS = Path.home() / ".cache/saccade_runs/20261225_free_questions/any"
KINDS = ["in view", "out of view, a recent one would do", "needs its old place", "needs old walls", "explores, recent sight would do", "explores, needs what it searched"]
CONDITIONS = ["all", "without 1", "without 2", "without 3", "without 4", "without any", "another maze's", "blind", "blind in the frame", "another thing"]


class Tap:
    """Between the motor and its four rounds."""
    out, blind, heard, mean, sums = (), None, None, None, None


def attention(q, empty, mem, whole=R.attention):
    """After the look only, every 4th frame (6 GB card)."""
    return whole(q[::4, :, 8:], empty[::4, :, 8:], type(mem)(mem.idx[::4], mem.geometry, mem.table, mem.n, mem.key[::4]))


plain = Ask.forward


def tapped(self, h, *a):
    r = self.round
    if Tap.heard is not None:
        Tap.heard.append(h)
    x = plain(self, h if Tap.blind is None else Tap.blind[r], *a)
    if Tap.sums is not None:
        Tap.sums[r] += x.float().sum(0)
    return Tap.mean[r].to(x.dtype).expand_as(x) if r in Tap.out else x


def cut(seen, t):
    """One frame of what is seen."""
    one = lambda z: None if z is None else z[:, t:t + 1]
    return type(seen)([tuple(one(z) for z in q) for q in seen.layers], *(one(getattr(seen, k)) for k in ("cond", "turn", "turns", "window", "before", "after", "row", "start", "pose")), seen.tokens)


@torch.no_grad()
def ask(motor, seen, store, goal, past, memory, out=(), blind=None, heard=None, asked=None):
    Tap.out, Tap.blind, Tap.heard = out, blind, heard
    motor.remember = lambda *_: memory
    logits, _, past = motor(seen, store, goal, past, asked=asked)
    Tap.out, Tap.blind, Tap.heard = (), None, None
    return logits, past


def kind(game, labels, t):
    o = game["goal"][t]
    full, things, layout = (labels[t, o + 6 * k] for k in range(3))
    known, shown = game["noticed"][t, o] > 0, game["shown"][t, o] > 0
    return np.select([shown & known, known & (full != layout), known & (full != things), known, full != layout], [0, 3, 2, 1, 5], 4)


def way(layout, a, b):
    """The squares of a shortest path from a to b, without its ends."""
    came, queue = {a: None}, deque([a])
    while queue:
        s = queue.popleft()
        if s == b:
            break
        for d in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            n = s[0] + d[0], s[1] + d[1]
            if n not in came and 0 <= n[0] < 15 and 0 <= n[1] < 15 and layout[n]:
                came[n] = s
                queue.append(n)
    path = []
    while b in came and came[b] is not None:
        b = came[b]
        path.append(b)
    return path[:-1]


def squares(point):
    return (point[..., :2] / 2 + 7.5).floor().clamp(0, 14).long()        # (x, y), as collect.py's place: 2 m squares, the maze's middle at 7.5


def main():
    mazes = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    torch.cuda.set_per_process_memory_fraction(0.45)                     # (it may run beside a game)
    world = World(Q.CFG["world"]["checkpoint"], 0)
    motor = Motor(Q.CFG, world.cfg).to(DEV).eval()
    motor.load_state_dict(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["motor"])
    for r, a in enumerate(motor.asks.values()):
        a.round = r
    Ask.forward, R.attention = tapped, attention
    remember, depths, B = motor.remember, Q.CFG["motor"]["goal_depths"], 2
    games = {s: [e for e in L.recorded(world.cfg, s)[0] if D.episode_fields(e)["size"] == 15] for s in ("monitor", "probe")}
    facts, S = L.recorded(world.cfg, "probe")[1], 20

    # each round's average answer, over other games
    Tap.sums, n = torch.zeros(4, 16, 256, device=DEV), 0
    streams, s, past = L.Lessons(games["monitor"], facts, 8, world.P, 1), world.begin(8, 1001 + S), {}
    for _ in range(1000 // S):
        for a, cc, seen, store in world.lessons(T.tensors(streams.next(S)), s, B):
            _, past[a] = ask(motor, seen, store, T.goals(world, cc, depths), past.get(a), remember(seen, store, False))
            n += B * S
    Tap.mean, Tap.sums = Tap.sums / n, None

    rows, looks = [], []
    for part in range(0, mazes, 8):
        streams = L.Lessons([e for e in games["probe"]][part:part + 8], facts, 8, world.P, part)
        s, past = world.begin(8, 1001 + S), {}
        for chunk in range(1000 // S):
            c = streams.next(S)
            for a, cc, seen, store in world.lessons(T.tensors(c), s, B):
                goal, p, new = T.goals(world, cc, depths), past.get(a, {}), {}
                memory = remember(seen, store, False)
                asked, answers = [], {}
                game = [streams.games[int(cc["world"][b, -1])] for b in range(B)]
                t = cc["ts"][:, world.P:].cpu().numpy()
                run = lambda name, *x, **k: answers.__setitem__(name, ask(motor, seen, store, *x, **k))
                run("all", goal, p.get("all"), memory, asked=asked)
                for r in range(4):
                    run(f"without {r + 1}", goal, p.get(f"without {r + 1}"), memory, out=(r,))
                run("without any", goal, p.get("without any"), memory, out=(0, 1, 2, 3), heard=(heard := []))
                blind = []
                run("blind", goal, p.get("blind"), memory, blind=heard, asked=blind)
                run("another maze's", goal, p.get("another maze's"), remember(seen, store, False, whose=torch.arange(B, device=DEV).flip(0)))
                # another thing, one it has noticed if there is one
                colours = cc["felt"].clone()
                for b, g in enumerate(game):
                    for i, u in enumerate(t[b]):
                        u = min(u, len(g["noticed"]) - 1)
                        o = [o for o in np.roll(np.arange(6), -int(g["goal"][u]) - 1)[:5]]
                        o = next((q for q in o if g["noticed"][u, q]), o[0])
                        colours[b, world.P + i, -3:] = torch.as_tensor(g["colours"][o], device=DEV)
                other = []
                run("another thing", T.goals(world, dict(cc, felt=colours), depths), p.get("another thing"), memory, asked=other)
                # one frame after another: only the chain within a frame is cut
                q, got = p.get("blind in the frame"), []
                token, mem, bulk = memory
                for u in range(S):
                    at = torch.arange(B, device=DEV) * S + u
                    few = type(mem)(mem.idx[at], mem.geometry, mem.table, mem.n, mem.key[at], mem.value[at])
                    one, heard = cut(seen, u), []
                    ask(motor, one, store, goal[:, u:u + 1], q, (token, few, bulk[at]), out=(0, 1, 2, 3), heard=heard)
                    x, q = ask(motor, one, store, goal[:, u:u + 1], q, (token, few, bulk[at]), blind=heard)
                    got.append(x)
                answers["blind in the frame"] = torch.cat(got, 1), q
                past[a] = {k: v[1] for k, v in answers.items()}
                if chunk * S < 80:
                    continue                                             # some past first
                teach = cc["teach"][:, world.P:].cpu().numpy()
                logp = torch.stack([answers[k][0] for k in CONDITIONS], 2).log_softmax(-1).cpu().numpy()        # [B, S, conditions, 6]
                W, X, Y = (torch.stack(z[:4]).float().unflatten(1, (B, S // 4)) for z in (asked, blind, other))    # [rounds, B, S / 4, H, T, 1 + n]
                idx = mem.idx.unflatten(0, (B, S))
                moved = lambda Z: (0.5 * (W - Z).abs().sum(-1)).mean((3, 4)).permute(1, 2, 0).cpu().numpy()     # [B, S, rounds]: total variation
                far, turn = moved(X), moved(Y)
                for b, g in enumerate(game):
                    key = g["key"].split(":")
                    labels = np.load(LABELS / f"labels-{int(key[1]):05d}.npz")[f"{key[2]}_any"]
                    layout = np.load(Q.RAW / f"raw-{int(key[1]):05d}.npz")[f"{key[2]}_layout"] > 0
                    ok = (teach[b] < L.NONE) & (t[b] < 1000)
                    u = np.minimum(t[b], 999)
                    kinds, who = kind(g, labels, u), part + a + b
                    for i in np.flatnonzero(ok):
                        rows.append(np.concatenate([[who, u[i], kinds[i], teach[b, i]], logp[b, i, :, teach[b, i]], logp[b, i].argmax(-1), far[b, i // 4], turn[b, i // 4]]))
                    for i in np.flatnonzero(ok & (np.arange(S) % 8 == 0)):
                        at, o = idx[b, i].clamp(min=0).long(), int(g["goal"][u[i]])
                        real, row, cell = idx[b, i] >= 0, at // 81 % len(store.point[b]), at % 81
                        sq = squares(store.point[b, row, cell])
                        shows = Q.shows(g["key"])[(row - seen.start[b, i]).clamp(0, 1000), cell]                # [n, 6]
                        eye = seen.pose[b, i]
                        here = squares(Q.SP.eye(eye[None])[0]).tolist()
                        goal_at = squares(torch.as_tensor(g["objects"][o])).tolist()
                        path = torch.zeros(15, 15, dtype=torch.bool, device=DEV)
                        for y, x in way(layout, (here[1], here[0]), (goal_at[1], goal_at[0])):
                            path[y, x] = True
                        thing = shows[:, o] & real
                        others = shows.any(-1) & ~shows[:, o] & real
                        on = path[sq[:, 1], sq[:, 0]] & ~thing & ~others & real
                        w = W[:, b, i // 4]                              # [rounds, H, T, 1 + n]
                        m = torch.stack([thing, others, on, real]).float()
                        share = torch.einsum("rhtn,kn->rhtk", w[..., 1:], m)
                        place = torch.zeros(*w.shape[:3], 225, device=DEV).index_add_(3, sq[:, 1] * 15 + sq[:, 0], w[..., 1:])
                        flat = place.flatten(0, 2)
                        top, most = flat.sum(-1).clamp(min=1e-6), flat.max(-1)
                        yx = torch.stack([torch.arange(225, device=DEV) // 15, torch.arange(225, device=DEV) % 15], -1)
                        close = (yx[most.indices][:, None] - yx[None]).abs().amax(-1) <= 1
                        one_place = (flat * close).sum(-1) / top         # of its attention on memories, the share within a square of its favourite
                        root = (torch.cat([flat, w[..., 0].flatten()[:, None]], -1)).clamp(min=0).sqrt()
                        spectrum = lambda z: (lambda e: float((-(e * e.clamp(min=1e-9).log()).sum()).exp()))(torch.linalg.eigvalsh(z @ z.T / len(z)).clamp(min=0))
                        found = most.indices[(flat.max(-1).values > 0.2)].unique()
                        looks.append(np.concatenate([[who, u[i], kinds[i], len(found), spectrum(root), *(spectrum(z) for z in root.unflatten(0, (4, 32)))], m[:3].sum(-1).cpu().numpy() / max(int(real.sum()), 1),
                                                     share[..., :3].mean((1, 2)).flatten().cpu().numpy(), w[..., 0].mean((1, 2)).cpu().numpy(), one_place.unflatten(0, (4, 32)).cpu().numpy().flatten(),
                                                     share[..., 0].flatten().cpu().numpy(), w[..., 0].flatten().cpu().numpy()]))
        print(part + 8, "mazes", flush=True)
    np.savez(sys.argv[1] + "-rounds.npz", rows=np.array(rows), looks=np.array(looks))
    table(np.array(rows), np.array(looks))


def table(rows, looks):
    n, C = len(CONDITIONS), 4
    who, kinds, teach, logp, pick, far, turn = rows[:, 0], rows[:, 2], rows[:, 3], rows[:, C:C + n], rows[:, C + n:C + 2 * n], rows[:, C + 2 * n:C + 2 * n + 4], rows[:, C + 2 * n + 4:]
    right = pick == teach[:, None]
    dice = np.random.default_rng(0)
    names = np.unique(who)
    draws = dice.choice(len(names), (1000, len(names)))

    def ci(x, m):
        """The mean over the moments m of x, and its 95% interval over mazes."""
        a, b = np.array([x[m & (who == k)].sum() for k in names]), np.array([(m & (who == k)).sum() for k in names])
        lo, hi = np.percentile(a[draws].sum(1) / b[draws].sum(1).clip(1), [2.5, 97.5])
        return f"{100 * a.sum() / max(b.sum(), 1):6.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"
    groups = [("everything", kinds >= 0)] + [(k, kinds == i) for i, k in enumerate(KINDS)]
    print("\nLIKE THE TEACHER, %; the other lines: points lost against `all` on the same moments [95% over mazes]")
    print(f"{'':22s}" + "".join(f"{k[:32]:>34s}" for k, _ in groups))
    print(f"{'moments':22s}" + "".join(f"{int(m.sum()):34d}" for _, m in groups))
    print(f"{'all':22s}" + "".join(f"{ci(right[:, 0].astype(float), m):>34s}" for _, m in groups))
    for i, k in enumerate(CONDITIONS[1:-1], 1):
        print(f"{k:22s}" + "".join(f"{ci(right[:, 0].astype(float) - right[:, i], m):>34s}" for _, m in groups))
    print("\nNATS lost x100 against `all`")
    for i, k in enumerate(CONDITIONS[1:-1], 1):
        print(f"{k:22s}" + "".join(f"{ci(logp[:, 0] - logp[:, i], m):>34s}" for _, m in groups))
    print("\nHOW MUCH OF ITS ATTENTION MOVES, by round: when blinded", np.round(100 * far.mean(0), 1), "% ; when asked for another thing", np.round(100 * turn.mean(0), 1), "%")
    print("\nWHERE THE QUESTIONS LOOK, after the look (attention, %; evenly spread in brackets)")
    k = looks[:, 2]
    for i, name in enumerate(KINDS):
        m = k == i
        if m.sum() < 10:
            continue
        x, even = looks[m][:, 12:].reshape(m.sum(), -1), 100 * looks[m][:, 9:12].mean(0)
        share, none, one = 100 * x[:, :12].reshape(-1, 4, 3).mean(0), 100 * x[:, 12:16].mean(0), 100 * np.median(x[:, 16:144].reshape(-1, 4, 32), axis=(0, 2))
        print(f"{name} ({m.sum()} moments): different questions, out of 128: {looks[m, 4].mean():.1f}, by round of 32: {np.round(looks[m, 5:9].mean(0), 1)}; places that some question settles on: {looks[m, 3].mean():.1f}")
        for r in range(4):
            print(f"   round {r + 1}: the thing {share[r, 0]:5.1f} ({even[0]:.2f})   other things {share[r, 1]:5.1f} ({even[1]:.2f})   the way there {share[r, 2]:5.1f} ({even[2]:.2f})   nothing {none[r]:5.1f}   "
                  f"within a square of its favourite (median question) {one[r]:.0f}%")
    m = np.isin(k, (1, 2, 3))
    s = 100 * looks[m][:, -256:-128].mean(0).reshape(4, 4, 8)            # [rounds, heads, tokens]
    print("\nON THE THING out of view, by question (round: its 32 questions, sorted)")
    for r in range(4):
        print(f"   {r + 1}:", " ".join(f"{v:.0f}" for v in sorted(s[r].flatten(), reverse=True)))


if __name__ == "__main__":
    main()
