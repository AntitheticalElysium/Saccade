"""AP1.6's answers to the frozen judge of the mazes (../20261223_maze_judge): does it know walls, do its commands count, does it remember what it no longer sees, also after turning right round. The judge
grades a file and knows no model. December's program (../20261222_maze_3d/answers.py) only knew December's memory; its questions, looks and passes (Asker) are used here as they are, so both agents answer through
the same code. New: how a maze is lived, what "other contents" are, and what Mamba foresees after each command.

    G="bash ../20261226_query_speed/run.sh gpu maze ../20261227_ap16_mazes/frozen_judge.py"
    $G CHECKPOINT dev OUT.npz [MAZES]        # then, in any Python: ../20261223_maze_judge/judge.py PANEL OUT.npz OUT.json
    $G CHECKPOINT turns OUT.npz [MAZES]      # at the end of whole turns on the spot (only what is recalled)

Not answered: `count`, whose question was faulty (the body was already against the thing in 86% of its touches; read.py contacts and paired.py ask it well), `parts` (those of December's memory) and `move_prompt`.
"""
import copy, sys, time
from pathlib import Path

from base import HERE, D, M, TR, torch                                   # (first: it puts AP1.6's package in its place)
import numpy as np
import judge as J                                                        # (the pictures' judge, for the way a maze is lived)
from read import RAW, load
from saccade import space as SP

sys.path.append(str(HERE.parent / "20261222_maze_3d"))
import answers as A

PANEL, P, FRAMES = RAW.parent / "panel", J.P, 4                          # (panel frames per pass: 4 x 8 levels of noise)


def lived(model, cfg, e):
    """One maze lived from its first moment under the panel's looks -> its fields and percepts, and its memory; every frame of it in one life, which Asker calls 1."""
    w, st = J.life(model, cfg, [e], [0, e.shard, e.slot])
    st.life.clamp_(max=1)
    return w, st


def holding(st, value):
    """The memory st with other contents: its own places, ages and keys."""
    z = copy.copy(st)
    z.value = value
    return z


def foreseen(model, w, embs, st, steps):
    """What Mamba expects of the frame that follows each of the six commands, given at each of `steps` [steps, 6, W]: the maze gone through again by Mamba alone, in the blocks of its life, asking the memory that it had."""
    c, (_, L), six, carry, out = w["c"], embs.shape[:2], torch.arange(6, device=embs.device), model.belief.initial(1, embs.device), {}

    def go(s, state, action):
        n, same = len(action), action.shape[1]
        x = model.belief.tokens(embs[:, s].expand(n, -1, -1), *(c[k][:, s].expand(n, same) for k in ("reward", "terminated")), action, c["felt"][:, s].expand(n, -1, -1))
        first = c["first"][:, s].expand(n, same)
        return model.belief(x, state, first.long().cumsum(1).repeat_interleave(2, 1), fresh=first)
    cuts = sorted({*range(0, L, 64), *steps, L})
    for a, b in zip(cuts, cuts[1:]):
        if a % 64 == 0:
            carry = (*carry[:-1], model.belief.recollection.past(st, t=P + a))
        if a in steps:
            out[a] = go(slice(a, a + 1), M.carry_rows(carry, torch.zeros_like(six)), six[:, None])[0][:, 1].float()
        _, carry = go(slice(a, b), carry, c["action"][:, a:b])
    out = torch.stack([out[t] for t in steps])
    was = torch.stack([w["before"][0, t + 1].float() for t in steps])
    off = (out[torch.arange(len(steps)), c["action"][0, list(steps)]] - was).norm() / was.norm()
    assert off < .02, f"after the command that was given, it expects something else than it did: {off:.1e}"
    return out


def where(raw, j, t, motion):
    """The camera's geometry after the motions [n, 3] (forward, left, turn to the left) from step t of a recorded maze (December's answers.py)."""
    (f, l, turn), R, one = motion.T, raw[f"{j}_rot"][t].reshape(3, 3), np.ones(len(motion))
    ahead = -R[:2, 2] / np.linalg.norm(R[:2, 2])
    at = raw[f"{j}_cam"][t] + np.concatenate([f[:, None] * ahead + l[:, None] * np.array([-ahead[1], ahead[0]]), 0 * one[:, None]], 1)
    spin = np.stack([np.stack([np.cos(turn), -np.sin(turn), 0 * one], 1), np.stack([np.sin(turn), np.cos(turn), 0 * one], 1), np.stack([0 * one, 0 * one, one], 1)], 1)
    g = SP.camera(at, spin @ R, np.ones((len(motion), 81)), A.FOCAL, A.CENTRE, 7)
    g[:, -SP.MOTION:] = motion
    return g


@torch.no_grad()
def answer(model, cfg, p, few=None):
    k, split, tic = model.denoiser.k_max, D.load_split(cfg), time.time()
    by = {D.episode_fields(e)["episode_id"]: e for s in ("dev", "final", "turns") for e in split[s]}
    mazes, forked = [by[f"maze-v2:{g}:{j}"] for g, j in p["mazes"]], "move_maze" in p
    blank = lambda key, *shape: np.full((len(p[f"{key}_maze"]), *shape), np.nan, np.float32)
    out = {"recall": blank("cell", 4), "distance": blank("cell", 2), **({"move": blank("move", 6, 3), "draw": blank("draw", 6, 6)} if forked else {})}
    embed, embs = model.belief.percept_embed, []
    model.belief.percept_embed = lambda *a: embs.append(embed(*a)) or embs[-1]
    fill, seeded = lambda v, n: torch.full((n,), v, device=J.DEV), lambda s: torch.Generator(J.DEV).manual_seed(int(s))
    with TR.autocast(J.DEV, cfg):
        few16 = split["train"][:: max(1, len(split["train"]) // 16)][:16 if few is None else 1]
        average = sum(lived(model, cfg, e)[1].value[:, :, P:].float().mean(2, keepdim=True) / len(few16) for e in few16)         # what an average memory holds, by patch of the screen
        for n in range(0, len(mazes) if few is None else int(few), 2):
            pair = []
            for e in mazes[n:n + 2]:
                embs.clear()
                pair.append((*lived(model, cfg, e), torch.cat(embs, 1)))
            for m, ((w, st, seen), (_, other, _)) in enumerate(zip(pair, pair[::-1])):
                c, on = w["c"], lambda key: np.flatnonzero(p[f"{key}_maze"] == n + m)
                ask = A.Asker(model, cfg, c, w["P"], w["record"], w["before"].float(), st)
                memories = (st, 1), (st, -1), (holding(st, average.expand_as(st.value).to(st.value.dtype).contiguous()), 1), (holding(st, other.value), 1)
                rows = on("cell").reshape(-1, 81)
                for r in (rows[i:i + FRAMES] for i in range(0, len(rows), FRAMES)):                       # --- recall: four memories, the same noise
                    t = torch.as_tensor(p["cell_t"][r[:, 0]].astype(np.int64), device=J.DEV)
                    f, true = len(t), w["P"].p[0, t].float()
                    for a, (store, world) in enumerate(memories):
                        view = ask.window(fill(0, f * k), t.repeat_interleave(k))
                        z, s = ask.noised(view, torch.arange(k, device=J.DEV).float().repeat(f), seeded(t[0]), same=k)
                        x, _ = ask(view, z, M.shortcut_code(s.long(), ask.e, k), store, fill(0, f * k), fill(world, f * k))
                        out["recall"][r, a] = (x.unflatten(0, (f, k)) - true[:, None]).square().mean((1, -1)).cpu().numpy()
                for r in np.array_split(rows, max(1, len(rows) // 16)):                                   # --- distance: read from the real view, and from one drawn from pure noise
                    t = torch.as_tensor(p["cell_t"][r[:, 0]].astype(np.int64), device=J.DEV)
                    x = ask.draw(ask.window(fill(0, len(t)), t), seeded(t[0]), st, fill(0, len(t)), fill(1, len(t)))
                    out["distance"][r] = torch.stack([model.distance(q).float() - SP.point(c["position"][0, t])[..., 3].log() for q in (w["P"].p[0, t].float(), x)], -1).cpu().numpy()
                if not forked:
                    continue
                rows, code = on("move"), model.movement                                                   # --- move: where each command leads
                for part in np.array_split(rows, max(1, len(rows) // 32)):
                    t, hid = torch.as_tensor(p["move_t"][part].astype(np.int64), device=J.DEV), []
                    view = ask.window(fill(0, len(t)), t)
                    z, s = ask.noised(view, fill(float(ask.tc), len(t)), seeded(part[0]))
                    ask(view, z, M.shortcut_code(s.long(), ask.e, k), st, fill(0, len(t)), fill(1, len(t)), hid)
                    tok, last = (q.repeat_interleave(6, 0) for q in (hid[0][:, -1], SP.motion(c["position"])[0, t]))
                    out["move"][part] = A.median(code, code.features(tok, torch.arange(6, device=J.DEV).repeat(len(t)), last)).view(-1, 6, 3).cpu().numpy()
                (g, j), rows, at = p["mazes"][n + m], on("draw"), {int(p["move_t"][i]): i for i in on("move")}
                after = foreseen(model, w, seen, st, [int(t) for t in p["draw_t"][rows]])
                with np.load(RAW / f"raw-{g:05d}.npz") as raw:                                            # --- draw: the picture after each, where the motion just foreseen leads
                    pictures = raw[f"{j}_fork_drawn_image"][np.searchsorted(raw[f"{j}_fork_drawn"], p["draw_fork"][rows])]
                    raw = {f"{j}_{q}": raw[f"{j}_{q}"] for q in ("rot", "cam")}
                for i in np.array_split(np.arange(len(rows)), max(1, len(rows) // 8)):
                    t = [int(q) for q in p["draw_t"][rows[i]]]
                    there = np.concatenate([where(raw, j, q, out["move"][at[q]].astype(np.float64)) for q in t])
                    view = ask.window(fill(0, 6 * len(t)), torch.tensor(t, device=J.DEV).repeat_interleave(6) + 1, belief=after[i].flatten(0, 1), position=torch.as_tensor(there, device=J.DEV),
                                      action=torch.arange(6, device=J.DEV).repeat(len(t)))
                    x = ask.draw(view, seeded(t[0]), st, fill(0, 6 * len(t)), fill(1, 6 * len(t)), same=6).unflatten(0, (len(t), 6))
                    true = model.perception.periphery(torch.as_tensor(pictures[i], device=J.DEV).flatten(0, 1)[:, None])[0][:, 0].float().unflatten(0, (len(t), 6))
                    out["draw"][rows[i]] = (x[:, :, None] - true[:, None]).square().mean((-1, -2)).cpu().numpy()
            print(f"mazes {n + 2}/{len(mazes)}, {time.time() - tic:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    checkpoint, split, to, *few = sys.argv[1:]
    got = answer(*load(checkpoint), dict(np.load(PANEL / f"{split}.npz")), *few)
    np.savez_compressed(to, **got)
    print({k: f"{100 * np.isfinite(v).all(tuple(range(1, v.ndim))).mean():.1f}% answered" for k, v in got.items()})
