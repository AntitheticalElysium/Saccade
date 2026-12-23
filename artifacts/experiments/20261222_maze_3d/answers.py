"""A maze model's answers to the judge's questions (20261223_maze_judge/judge.py grades them). It reads the panel's questions, never its truths.

    PYTHONPATH=<this folder> python -P answers.py CHECKPOINT PANEL.npz OUT.npz [PAIRS]      # PAIRS: only the first few pairs of mazes
    PYTHONPATH=<this folder> python -P answers.py --rehearse PANEL.npz                      # two pairs, an untrained model: that it runs, and its own checks

Real history from the start, uniform looks. Per pair of mazes (they lend each other contents):
  belief     one pass with the real instruction, and one per object of the maze with that object asked for instead, branching where each
             instruction was given; at every step all six commands. So "had it been asked for g" and "had it done a" are the model's own beliefs
  recall     each panel frame's coarse tokens, denoised from every signal level, with its own memory; none; its own places, ages and keys
             holding average contents (of 16 training mazes, by patch of the screen); the same holding the other maze's. recall_drawn: from pure noise
  parts      its own memory again; with the screen record emptied; with a memory written by a pass that recalled nothing; choosing without the
             direction each place was seen from; and without turning what is recalled
  distance   log (distance read from a token / true distance), of the real token and of the one drawn from pure noise
  move       the movement head's medians for each command. move_prompt: with another object asked for since the instruction was given
  draw       the frame after each command, drawn at the place the movement head gives, against the true pictures after each
  count      the chance of a reward before the next frame is seen, for each object asked for
"""
import copy, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from saccade import data as D, model as M, space as SP, train as TR

DEV, P = torch.device("cuda"), 8
FOCAL, CENTRE = 32 / np.tan(np.radians(40)), 32.
RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
OBJECTS, FRAMES = 6, 8                                                 # at most, in a maze; panel frames per pass


def encode(model, pair):
    """Uniform looks over two whole mazes: the chunk, percepts, their embeddings for Mamba, and the record before each frame (host)."""
    recs = []
    for i, e in enumerate(pair):
        rng = np.random.default_rng([0, e.shard, e.slot])
        recs.append([(i, i + 1, t, *D.fixation_prior(rng, ())) for t in range(e.T + 1)])
    c = TR.tensors(D.gather(pair, recs, None), DEV)
    parts, embs, reads, state = [], [], [], model.record.zero(2, DEV)
    for a in range(0, c["first"].shape[1], 128):
        s = slice(a, a + 128)
        q = model.perception(c["frames"][:, s], c["fixation"][:, s])
        before, after = model.record.scan(q.p, c["first"][:, s], state)
        state = after[:, -1].clone()
        parts.append(q.parts()), embs.append(model.belief.percept_embed(q, after)), reads.append(before.bfloat16().cpu())
    c = {**c, "world": torch.ones_like(c["world"]), "episode": torch.ones_like(c["episode"])}      # one world: a frame may be pointed at either store
    return c, M.Percept(*(torch.cat(z, 1) for z in zip(*parts)), c["fixation"]), torch.cat(embs, 1), torch.cat(reads, 1)


def believe(model, c, emb, colours):
    """[L + 1, 2, 1 + OBJECTS, 6, W]: the belief predicted for each frame, had each command been given before it; lane 0 as it was asked, lane
    1 + g had object g been asked for since the present instruction. And the chance of a reward for lanes 1 on. colours: each maze's."""
    b, L, lanes, reward = model.belief, emb.shape[1], 1 + OBJECTS, []
    felt = c["felt"][:, :, None].repeat(1, 1, lanes, 1)
    for m, q in enumerate(colours):
        felt[m, :, 1:1 + len(q), SP.MOTION:] = q
    asked = c["felt"][..., SP.MOTION:]
    new = torch.cat([torch.ones_like(c["first"][:, :1]), (asked[:, 1:] != asked[:, :-1]).any(-1)], 1)
    carry, out = b.initial(2 * lanes, DEV), torch.zeros(L + 1, 2, lanes, 6, emb.shape[-1], device=DEV, dtype=torch.float16)
    every, one = torch.arange(6, device=DEV).repeat(2 * lanes), torch.tensor(1., device=DEV)
    for t in range(L):
        if new[:, t].any():                                              # an instruction: every lane starts from what really happened
            real = torch.arange(2, device=DEV).repeat_interleave(lanes) * lanes
            carry = M.carry_rows(carry, torch.where(new[:, t].repeat_interleave(lanes), real, torch.arange(2 * lanes, device=DEV)))
        wide = lambda q: q[:, t, None].expand(2, lanes, *q.shape[2:]).flatten(0, 1).repeat_interleave(6, 0)[:, None]
        x = b.tokens(wide(emb), wide(c["reward"]), wide(c["terminated"]), every[:, None], felt[:, t].flatten(0, 1).repeat_interleave(6, 0)[:, None])
        y, after = b(x, M.carry_rows(carry, torch.arange(2 * lanes, device=DEV).repeat_interleave(6)), backend="contiguous")
        out[t + 1] = y[:, 1].view(2, lanes, 6, -1)
        did = c["action"][:, t].repeat_interleave(lanes)
        carry = M.carry_rows(after, torch.arange(2 * lanes, device=DEV) * 6 + did)
        h = model.outcome.features(y[:, 1], None)
        reward.append(model.outcome.reward_logp(h, one.expand(len(h))).exp().view(2, lanes, 6)[:, 1:])
    return out, torch.stack(reward), new


def write(model, cfg, c, Pe, record, bp, gen, silent=False):
    """Both mazes' stores over their whole length, in the context role. silent: the pass that writes recalls nothing."""
    den, k, tc = model.denoiser, model.denoiser.k_max, cfg["shortcut"]["context_signal"]
    L, st = c["first"].shape[1], den.place.store(2, P + c["first"].shape[1], DEV, blank=P)
    for a in range(0, L, 64):
        j = torch.arange(a - P, min(a + 64, L), device=DEV)
        ok, j = (j[None] >= 0).expand(2, -1), j.clamp(min=0)
        cc = {**{q: c[q][:, j] for q in ("position", "episode", "world", "first", "prev_action", "fixation")}, "valid": ok}
        run = den.place.run(st, M.Percept(*(z[:, j[P:]] for z in (*Pe.parts(), Pe.fix))), cc, P)
        if silent:
            n = ok.shape[1]                                              # the same rows, asked for by frames of no world: nothing to read
            row = torch.arange(st.t - P, st.t - P + n, device=DEV).expand(2, -1).flatten()
            lane, none = torch.arange(2, device=DEV).repeat_interleave(n), torch.full((2 * n,), -1, device=DEV)
            run.index = st.candidates(lane, row, cc["position"].flatten(0, 1), none, cc["episode"].flatten(), st.t + n - P)
        z = tuple(q[:, j] for q in Pe.parts())
        z = tuple(q.to(o.dtype) for q, o in zip(M.context_noise(tuple(q.float() for q in z), tc / k, gen), z))
        code = torch.full(ok.shape, M.shortcut_code(tc, k.bit_length() - 1, k), device=DEV)
        den(z, code, cc["prev_action"], (model.belief.memory(bp[:, j]), record[:, j.cpu()].to(DEV)), cc["fixation"], cc["episode"], ok, cc["position"], run)
        st.t += len(j) - P
    return st


def median(head, h):
    """Each coordinate's median given the medians before it [B, D]."""
    x = h.new_zeros(len(h), 0).float()
    for i in range(len(head.out)):
        k = (head.logits(h, i, x).softmax(-1).cumsum(-1) < 0.5).sum(-1)
        x = torch.cat([x, head.lo[i] + head.width[i] * (k[:, None] + 0.5)], -1)
    return x


class Asker:
    """Passes over windows of nine frames that end at a chosen one, reading a chosen store."""

    def __init__(self, model, cfg, c, Pe, record, bp, st):
        self.m, self.cfg, self.c, self.Pe, self.record, self.bp, self.st = model, cfg, c, Pe, record, bp, st
        self.k, self.tc = model.denoiser.k_max, cfg["shortcut"]["context_signal"]
        self.e = self.k.bit_length() - 1

    def window(self, lane, t, belief=None, position=None, action=None):
        """For each row (lane, last frame t): the window's facts; the last frame's belief, geometry and command may be given instead."""
        j = t[:, None] + torch.arange(-P, 1, device=DEV)
        ok, j, i = j >= 0, j.clamp(min=0), lane[:, None]
        last = j.clamp(max=self.c["first"].shape[1] - 1)                 # (a frame after the end of the maze: only what is given is read)
        w = {q: self.c[q][i, last].clone() for q in ("position", "prev_action", "fixation", "episode", "world")}
        b, rec = self.bp[i, j].clone(), self.record[i.cpu(), j.cpu()].to(DEV)
        for q, new in ((w["position"], position), (w["prev_action"], action), (b, belief)):
            if new is not None and new.ndim == q.ndim:
                q[:] = new
            elif new is not None:
                q[:, -1] = new
        x = tuple(q[i, last].float() for q in self.Pe.parts())
        return dict(w, valid=ok, belief=b, record=rec, x=x, lane=lane, row=j + P)

    def noised(self, w, levels, gen, same=1):
        """The window's percepts, its past at the context signal and its last frame at `levels` [B]; every `same` rows share their noise."""
        B = len(levels)
        s = torch.full((B, P + 1), float(self.tc), device=DEV)
        s[:, -1] = levels
        n = tuple(torch.randn((B // same, *q.shape[1:]), device=DEV, generator=gen).repeat_interleave(same, 0) for q in w["x"])
        return tuple((1 - M._bcast(s / self.k, q)) * a + M._bcast(s / self.k, q) * q for q, a in zip(w["x"], n)), s

    def __call__(self, w, z, code, store, source, world, hidden=None):
        """source [B]: the stream of `store` each row reads; world [B]: 1, or -1 for no memory. -> the last frame's coarse tokens and lighting."""
        full = lambda v: v[:, None].expand(-1, P + 1)
        run = M.PlaceRun(self.m.denoiser.place, store, full(source), w["row"], w["position"], full(world), torch.ones_like(w["row"]), self.st.t)
        z = tuple(q.to(p.dtype) for q, p in zip(z, self.Pe.parts()))
        o = self.m.denoiser(z, code, w["prev_action"], (self.m.belief.memory(w["belief"]), w["record"]), w["fixation"], w["episode"], w["valid"], w["position"], run, hidden)
        return o[0][:, -1].float(), o[2][:, -1].float()

    def draw(self, w, gen, store, source, world, same=1):
        """The last frame's coarse tokens from pure noise, in k_max of the finest steps: the larger steps of the sampler are only learned from
        update shortcut.bootstrap_start on, after a pilot's end."""
        z, _ = self.noised(w, torch.zeros(len(source), device=DEV), gen, same)
        code = torch.full(w["row"].shape, M.shortcut_code(self.tc, self.e, self.k), device=DEV)
        for i in range(self.k):
            code[:, -1] = M.shortcut_code(i, self.e, self.k)
            for q, x in zip((z[0], z[2]), self(w, z, code, store, source, world)):
                q[:, -1] += (x.clamp(-3, 3) - q[:, -1]) / (self.k - i)
        return z[0][:, -1]


@torch.no_grad()
def answer(model, cfg, p, pairs=None):
    split = D.load_split(cfg)
    dev = {D.episode_fields(e)["episode_id"]: e for k in ("dev", "final", "turns") for e in split[k]}
    mazes = [dev[f"maze-v2:{g}:{j}"] for g, j in p["mazes"]]
    den, k = model.denoiser, model.denoiser.k_max
    forked, blank = "move_maze" in p, lambda key, *shape: np.full((len(p[f"{key}_maze"]), *shape), np.nan)
    out = {"recall": blank("cell", 4), "recall_drawn": blank("cell", 4), "parts": blank("cell", 5), "distance": blank("cell", 2)}
    if forked:
        out |= {"move": blank("move", 6, 3), "move_prompt": blank("move", 6, 3), "draw": blank("draw", 6, 6), "count": blank("count", OBJECTS)}
    average, checks = 0, {}
    train = [e for e in split["train"]][:: max(1, len(split["train"]) // 16)][:16]
    for i in range(0, len(train), 2):                                    # what an average memory holds, by patch of the screen
        with TR.autocast(DEV, cfg):
            c, Pe, emb, record = encode(model, train[i:i + 2])
            y, _ = model.belief(model.belief.tokens(emb, c["reward"], c["terminated"], c["action"], c["felt"]), model.belief.initial(2, DEV))
            bp = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)
            st = write(model, cfg, c, Pe, record, bp, torch.Generator(DEV).manual_seed(i))
        average = average + st.value[:, :, P:st.t].float().mean((1, 2)) / (len(train) // 2)
    for n in range(0, len(mazes) if pairs is None else 2 * pairs, 2):
        gen = torch.Generator(DEV).manual_seed(n)
        raws = [(np.load(RAW / f"raw-{g:05d}.npz"), j) for g, j in p["mazes"][n:n + 2]]
        colours = [torch.as_tensor(r[f"{j}_colours"], device=DEV) for r, j in raws]
        with TR.autocast(DEV, cfg):
            c, Pe, emb, record = encode(model, mazes[n:n + 2])
            L = c["first"].shape[1]
            B, reward, new = believe(model, c, emb, colours)
            lane_ = torch.arange(2, device=DEV)
            as_done = torch.stack([B[t + 1, :, :][lane_, :, c["action"][:, t]] for t in range(L - 1)], 1).float()   # [2, L - 1, lanes, W]
            bp = torch.cat([torch.zeros_like(as_done[:, :1, 0]), as_done[:, :, 0]], 1)
            y, _ = model.belief(model.belief.tokens(emb, c["reward"], c["terminated"], c["action"], c["felt"]), model.belief.initial(2, DEV))
            near = lambda a, b: float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-6))
            checks["belief step by step, against whole"] = max(checks.get("belief step by step, against whole", 0), near(bp[:, 1:], y[:, 1::2][:, :-1]))
            goal = [torch.as_tensor(r[f"{j}_goal"].astype(np.int64), device=DEV) for r, j in raws]
            same = max(near(as_done[m, torch.arange(L - 1), 1 + goal[m][:-1]], as_done[m, :, 0]) for m in range(2))
            checks["asked for the real object, against the real belief"] = max(checks.get("asked for the real object, against the real belief", 0), same)
            st = write(model, cfg, c, Pe, record, bp, gen)
            quiet = write(model, cfg, c, Pe, record, bp, torch.Generator(DEV).manual_seed(n), silent=True)
            mean, swapped = copy.copy(st), copy.copy(st)
            mean.value, swapped.value = average[:, None, None].expand_as(st.value).to(st.value.dtype).contiguous(), st.value.flip(1)
            ask = Asker(model, cfg, c, Pe, record, bp, st)
            for m in range(2):
                on = lambda key: np.flatnonzero(p[f"{key}_maze"] == n + m)
                # --- recall: four memories, the same noise
                rows = on("cell").reshape(-1, 81)
                times = torch.as_tensor(p["cell_t"][rows[:, 0]].astype(np.int64), device=DEV)
                for i in range(0, len(times), FRAMES):
                    r, t = rows[i:i + FRAMES], times[i:i + FRAMES]
                    f, true = len(t), Pe.p[m, t].float()
                    fill = lambda v, B_: torch.full((B_,), v, device=DEV)
                    for a, (store, source, world) in enumerate(((st, m, 1), (st, m, -1), (mean, m, 1), (swapped, m, 1))):
                        seed = lambda: torch.Generator(DEV).manual_seed(int(t[0]))
                        w = ask.window(fill(m, f * k), t.repeat_interleave(k))
                        z, s = ask.noised(w, torch.arange(k, device=DEV).float().repeat(f), seed(), same=k)
                        x, _ = ask(w, z, M.shortcut_code(s.long(), ask.e, k), store, fill(source, f * k), fill(world, f * k))
                        out["recall"][r, a] = (x.unflatten(0, (f, k)) - true[:, None]).square().mean((1, -1)).cpu().numpy()
                        x = ask.draw(ask.window(fill(m, f), t), seed(), store, fill(source, f), fill(world, f))
                        out["recall_drawn"][r, a] = (x - true).square().mean(-1).cpu().numpy()
                        if a == 0:
                            far = SP.point(c["position"][m, t])[..., 3].log()
                            out["distance"][r] = torch.stack([model.distance(q).float() - far for q in (true, x)], -1).cpu().numpy()
                    out["parts"][r, 0] = out["recall"][r, 0]
                    for a, store, weights, off in ((1, st, None, None), (2, quiet, None, None), (3, st, den.place.pair, slice(6, 8)), (4, st, den.place.turn, slice(None))):
                        if weights is not None:
                            kept = weights.detach().clone()
                            weights[off] = 0
                        w = ask.window(fill(m, f * k), t.repeat_interleave(k))
                        if a == 1:
                            w["record"] = torch.zeros_like(w["record"])
                        z, s = ask.noised(w, torch.arange(k, device=DEV).float().repeat(f), seed(), same=k)
                        x, _ = ask(w, z, M.shortcut_code(s.long(), ask.e, k), store, fill(m, f * k), fill(1, f * k))
                        out["parts"][r, a] = (x.unflatten(0, (f, k)) - true[:, None]).square().mean((1, -1)).cpu().numpy()
                        if weights is not None:
                            weights.copy_(kept)
                if not forked:
                    continue
                # --- move: every command, as asked and had another object been asked for
                rows, since = on("move"), torch.cummax(torch.where(new[m], torch.arange(L, device=DEV), 0), 0)[0]
                for part in np.array_split(rows, max(1, len(rows) // 32)):
                    t = torch.as_tensor(p["move_t"][part].astype(np.int64), device=DEV)
                    b, other = len(t), 1 + (goal[m][t] + 1) % len(colours[m])
                    j = (t[:, None] + torch.arange(-P, 1, device=DEV)).clamp(min=0)
                    alt = torch.cat([torch.zeros_like(as_done[m, :1]), as_done[m]])[j, other[:, None]]             # the belief before frame j, asked for `other`
                    alt = torch.where((j > since[t][:, None])[..., None], alt, bp[m, j])                            # but only since that instruction
                    w = ask.window(torch.full((2 * b,), m, device=DEV), t.repeat(2), belief=torch.cat([bp[m, j], alt]))
                    g = torch.Generator(DEV).manual_seed(int(part[0]))
                    z, s = ask.noised(w, torch.full((2 * b,), float(ask.tc), device=DEV), g)
                    z = tuple(torch.cat([q[:b], q[:b]]) for q in z)                                                 # the same noise for both
                    hid = []
                    ask(w, z, M.shortcut_code(s.long(), ask.e, k), st, torch.full((2 * b,), m, device=DEV), torch.ones(2 * b, device=DEV, dtype=torch.long), hid)
                    tok, last = hid[0][:, -1].repeat_interleave(6, 0), SP.motion(c["position"])[m, t].repeat(2, 1).repeat_interleave(6, 0)
                    x = median(model.movement, model.movement.features(tok, torch.arange(6, device=DEV).repeat(2 * b), last)).view(2, b, 6, 3).double().cpu().numpy()
                    out["move"][part], out["move_prompt"][part] = x
                # --- draw: the picture after each command, where the movement head says it leads
                at = {int(v): i for i, v in zip(on("move"), p["move_t"][on("move")])}
                raw, j_ = raws[m]
                pictures = raw[f"{j_}_fork_drawn_image"]
                for i, r in enumerate(on("draw")):
                    t = int(p["draw_t"][r])
                    f, l, turn = out["move"][at[t]].T
                    R, pos = raw[f"{j_}_rot"][t].reshape(3, 3), raw[f"{j_}_cam"][t]
                    ahead = -R[:2, 2] / np.linalg.norm(R[:2, 2])
                    where = pos + np.concatenate([f[:, None] * ahead + l[:, None] * np.array([-ahead[1], ahead[0]]), np.zeros((6, 1))], 1)
                    spin = np.stack([np.stack([np.cos(turn), -np.sin(turn), 0 * turn], 1), np.stack([np.sin(turn), np.cos(turn), 0 * turn], 1), np.tile([0., 0, 1], (6, 1))], 1)
                    geometry = SP.camera(where, spin @ R, np.ones((6, 81)), FOCAL, CENTRE, 7)
                    geometry[:, -SP.MOTION:] = np.stack([f, l, turn], 1)
                    six = torch.arange(6, device=DEV)
                    w = ask.window(torch.full((6,), m, device=DEV), torch.full((6,), t + 1, device=DEV), belief=B[t + 1, m, 0].float(),
                                   position=torch.as_tensor(geometry, device=DEV), action=six)
                    x = ask.draw(w, torch.Generator(DEV).manual_seed(t), st, torch.full((6,), m, device=DEV), torch.ones(6, device=DEV, dtype=torch.long), same=6)
                    true = model.perception.periphery(torch.as_tensor(pictures[i], device=DEV)[:, None])[0][:, 0].float()
                    out["draw"][r] = (x[:, None] - true[None]).square().mean((-1, -2)).cpu().numpy()
                rows = on("count")
                out["count"][rows] = reward[p["count_t"][rows].astype(int), m, :, p["count_action"][rows].astype(int)].float().cpu().numpy()
        print(f"mazes {n + 2}/{len(mazes)}", {q: f"{v:.1e}" for q, v in checks.items()}, flush=True)
    return out


def main():
    rehearse = sys.argv[1] == "--rehearse"
    p = dict(np.load(sys.argv[2]))
    if rehearse:
        torch.manual_seed(0)
        cfg = TR.load_cfg()
        model = M.M0(cfg)
        with torch.no_grad():
            for q in model.parameters():                                 # its gates open, so that every path is walked
                q.add_(torch.randn_like(q) * 0.03)
    else:
        ck = torch.load(sys.argv[1], weights_only=False, map_location="cpu", mmap=True)
        cfg, model = ck["cfg"], M.M0(ck["cfg"])
        model.load_state_dict(ck["model"])
    pairs = 2 if rehearse else int(sys.argv[4]) if len(sys.argv) > 4 else None
    out = answer(model.to(DEV).eval(), cfg, p, pairs)
    if not rehearse:
        np.savez_compressed(sys.argv[3], **out)
    print({k: (v.shape, f"answered {100 * np.isfinite(v).any(tuple(range(1, v.ndim))).mean():.1f}%") for k, v in out.items()})


if __name__ == "__main__":
    main()
