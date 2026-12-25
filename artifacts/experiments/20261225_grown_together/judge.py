"""How well does an agent redraw what it no longer sees? In pictures, not in its own codes, so that two agents can be compared (PLAN.md, claim 1).

    [NEW=1] ./run.sh craftax|maze judge.py read CHECKPOINT OUT.npz [WORLDS]      # NEW=1: an agent with one way of asking; without: today's
    [NEW=1] ./run.sh craftax|maze judge.py compare NEW.npz OLD.npz               # place by place, world by world
    [NEW=1] ./run.sh craftax|maze judge.py foresee CHECKPOINT OUT.npz [WORLDS]   # claim 5: how well Mamba foresees what comes next, all along a world
    [NEW=1] ./run.sh craftax|maze judge.py rules NEW.npz [OLD.npz]               # ... with another world's memories, with none, and against today's agent

Held-out worlds (Craftax: 144 persistent DEV worlds, several lives each; mazes: the 96 of the frozen judge, on its own frames), lived with looks drawn at random, the same for
every agent. At chosen frames the coarse picture is denoised from every level of noise, with the agent's own memory and with none, under the same noise. Each drawn code is turned
into the 3 x 3 colours it stands for by a small reader, fitted for that agent on other worlds by one recipe; what the reader makes of the real code is the best there is.

Cells are sorted by the simulator, never by the agent:
    in view        seen within the last 8 frames
    out of view    seen earlier in this life (mazes: 65 steps ago or more), and unchanged
    earlier life   last seen in an earlier life, and unchanged                          (Craftax)
    revised        it once was something else, and has been seen since as it is now     (Craftax: here an old sighting misleads)
    other angle    out of view, and only ever seen from other directions                (mazes)
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from saccade import data as D, model as M, train as TR

DEV, P, MAZE = torch.device("cuda"), 8, hasattr(M, "SP")
KINDS = ("in view", "out of view", "earlier life", "revised", "other angle", "never seen")
FRAMES = {"out of view": 16, "earlier life": 12, "revised": 16}          # Craftax: frames per world and kind, at most (a frame counts for all its cells)
PANEL = Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"
SENSOR = lambda cfg: cfg["memory"].get("sensor")


def coarse(frames):
    """Each cell's 3 x 3 colours in [-1, 1] [.., 81, 27]."""
    f = frames[..., :3].reshape(-1, 63, 63, 3)
    x = f.reshape(-1, 9, 7, 9, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7).float()
    return (F.adaptive_avg_pool2d(x, 3) / 127.5 - 1).reshape(*frames.shape[:-3], 81, 27)


def life(model, cfg, eps, seed, notes=True, other=None):
    """One world lived from its first moment, with looks drawn at random: -> its fields, percepts, spatial record (host), the belief before each frame and the state after it; and its
    store, written as in life. An agent with one way of asking lives block by block (train.live; notes: whether the denoiser writes its own; other: the store that Mamba asks in
    place of its own); today's, in one pass, its places written afterwards."""
    rng = np.random.default_rng(seed)
    recs = [(i, 1, t, *D.fixation_prior(rng, ())) for i, e in enumerate(eps) for t in range(e.T + 1)]
    c = TR.tensors(D.gather(eps, [recs], SENSOR(cfg)), DEV)
    parts, embs, reads, state = [], [], [], model.record.zero(1, DEV)
    for a in range(0, len(recs), 256):
        s = slice(a, a + 256)
        q = model.perception(c["frames"][:, s], c["fixation"][:, s])
        before, after = model.record.scan(q.p, c["first"][:, s], state)
        state = after[:, -1].clone()
        parts.append(q.parts()), embs.append(model.belief.percept_embed(q, after)), reads.append(before.bfloat16().cpu())
    w = dict(c=c, P=M.Percept(*(torch.cat(z, 1) for z in zip(*parts)), c["fixation"]), record=torch.cat(reads, 1))
    noise = lambda: torch.Generator(DEV).manual_seed(1) if notes else None
    if hasattr(TR, "live"):
        w["before"], w["after"], st = TR.live(model, cfg, c, w["P"], torch.cat(embs, 1), w["record"], noise(), other)
        return w, st
    x = model.belief.tokens(torch.cat(embs, 1), *(c[k] for k in ("reward", "terminated", "action", "felt") if k in c))
    y, _ = model.belief(x, model.belief.initial(1, DEV), c["first"].long().cumsum(1).repeat_interleave(2, 1), fresh=torch.arange(len(recs), device=DEV)[None] == 0)
    w["before"], w["after"] = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~c["first"])[..., None], y[:, ::2]
    if not notes:
        return w, None
    place, L, gen = model.denoiser.place, len(recs), noise()
    st = place.store(1, P + L, DEV, blank=P)
    for a in range(0, L, 64):
        j = torch.arange(a - P, min(a + 64, L), device=DEV)
        ok, j = j[None] >= 0, j.clamp(min=0)
        cc = {**{n: v[:, j] for n, v in c.items() if n != "frames"}, "valid": ok}
        run = place.run(st, M.Percept(*(z[:, j[P:]] for z in (*w["P"].parts(), w["P"].fix))), cc, P)
        M.place_context(model.denoiser, tuple(z[:, j] for z in w["P"].parts()), cc["prev_action"], (model.belief.memory(w["before"][:, j]), w["record"][:, j.cpu()].to(DEV)),
                        cc["fixation"], cc["episode"], ok, cc["position"], run, cfg, gen)
        st.t += len(j) - P
    return w, st


def draw(model, cfg, w, st, t, none=True):
    """Frame t's coarse codes, from every level of noise [1 or 2, levels, 81, 16]: with its own memory, and with none."""
    den, sc, c, k = model.denoiser, cfg["shortcut"], w["c"], model.denoiser.k_max
    sl, rep = slice(max(0, t - P), t + 1), lambda q: q[:, slice(max(0, t - P), t + 1)].expand(k, *q[:, slice(max(0, t - P), t + 1)].shape[1:])
    n, gen = sl.stop - sl.start, torch.Generator(DEV).manual_seed(t)
    x0 = tuple(rep(q).float() for q in w["P"].parts())
    noise = tuple(torch.randn(q.shape[1:], device=DEV, generator=gen).expand_as(q) for q in x0)
    sg = torch.full((k, n), sc["context_signal"], device=DEV)
    sg[:, -1] = torch.arange(k, device=DEV)
    z = tuple(((1 - M._bcast(sg / k, q)) * a + M._bcast(sg / k, q) * q).to(p.dtype) for q, a, p in zip(x0, noise, w["P"].parts()))
    row = torch.arange(sl.start, sl.stop, device=DEV).expand(k, -1) + P
    memory, out = (model.belief.memory(rep(w["before"])), w["record"][:, sl].to(DEV).expand(k, -1, -1, -1)), []
    for world in (rep(c["world"]), torch.full((k, n), -1, device=DEV))[:1 + none]:
        run = M.PlaceRun(den.place, st, torch.zeros_like(row), row, rep(c["position"]), world, rep(c["episode"]), st.t)
        out.append(den(z, M.shortcut_code(sg, k.bit_length() - 1, k), rep(c["prev_action"]), memory, rep(c["fixation"]), rep(c["episode"]), rep(c["valid"]), rep(c["position"]), run)[0][:, -1].float())
    return torch.stack(out)


class Reader:
    """From a cell's coarse code and the frame's light to its colours: fitted for one agent, on the monitor worlds' real codes, by one recipe for all."""

    def __init__(self, model, cfg, eps):
        x, y, gen = [], [], torch.Generator(DEV).manual_seed(0)
        for i in np.random.default_rng(0).permutation(len(eps))[:48]:
            f = D.episode_fields(eps[i])["observations"]
            f = f[torch.linspace(0, len(f) - 1, min(len(f), 32)).long()].to(DEV)
            p, v = model.perception.periphery(f)
            x.append(torch.cat([p.float(), v.float()[:, None].expand(-1, 81, -1)], -1).flatten(0, 1)), y.append(coarse(f).flatten(0, 1))
        x, y = torch.cat(x), torch.cat(y)
        with torch.random.fork_rng(devices=[DEV]):
            torch.manual_seed(0)
            self.net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 27)).to(DEV)
        opt = torch.optim.AdamW(self.net.parameters(), 2e-3)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            for _ in range(3000):
                i = torch.randint(len(x), (4096,), device=DEV, generator=gen)
                loss = F.mse_loss(self.net(x[i]), y[i])
                opt.zero_grad(), loss.backward(), opt.step(), plan.step()
        self.error = float(loss)

    def __call__(self, p, v):
        with torch.autocast("cuda", enabled=False):
            return self.net(torch.cat([p.float(), v.float().expand(*p.shape[:-1], -1)], -1))


def sorted_craftax(eps):
    """[frames, 81]: each cell's kind by the simulator (index in KINDS; -1: left out: a creature covers it or covered it then, it changed unseen, or it isn't the world)."""
    with np.load(TR.ROOT / eps[0].store / f"labels/batch-{eps[0].shard:06d}.npz") as z:
        first = np.r_[0, np.cumsum(z["ep_T"] + 1)]
        rows = np.concatenate([np.arange(first[e.slot], first[e.slot + 1]) for e in eps])
        view, pos = z["s_view"][rows].reshape(-1, 63), z["s_pos"][rows]
        covered = np.zeros((len(rows), 63), bool)
        covered[:, 31] = True
        for m in ("zombies", "cows", "skeletons", "arrows"):
            at = z[f"s_{m}_p"][rows] - pos[:, None] + (3, 4)
            i, j = np.nonzero(z[f"s_{m}_m"][rows] & ((at >= 0) & (at < (7, 9))).all(-1))
            covered[i, at[i, j] @ (9, 1)] = True
    life, off = np.repeat(np.arange(len(eps)), [e.T + 1 for e in eps]), np.stack(np.divmod(np.arange(63), 9), 1) - (3, 4)
    seen, block, once, out = np.full((90, 90), -1), np.full((90, 90), -1), np.zeros((90, 90), bool), np.full((len(rows), 81), -1)
    for t in range(len(rows)):
        r, c = (pos[t] + off + 10).T
        u, was, changed = seen[r, c], block[r, c], once[r, c]
        away = (t - u > 8) | (life[np.maximum(u, 0)] != life[t])
        k = np.where(u < 0, 5, np.where(~away, 0, np.where(was != view[t], -1, np.where(changed, 3, np.where(life[np.maximum(u, 0)] != life[t], 2, 1)))))
        out[t, :63] = np.where(covered[t], -1, k)
        now = np.where(covered[t], -1, view[t])
        once[r, c] = changed | ((was >= 0) & (now >= 0) & (was != now))
        seen[r, c], block[r, c] = t, np.where(now >= 0, now, was)
        # (a covered sighting tells nothing of the ground: what was known of it stays, and it counts as seen)
    return out


class Panel:
    """The held-out worlds, the frames that are read in each, and the kind of each cell there (index in KINDS; -1: left out). No agent has a say in it."""

    def __init__(self, split):
        if MAZE:
            self.z = dict(np.load(PANEL))
            by = {D.episode_fields(e)["episode_id"]: e for k in ("dev", "final") for e in split[k]}
            self.worlds = [[by[f"maze-v2:{g}:{j}"]] for g, j in self.z["mazes"]]
        else:
            dev = [e for e in split["dev"] if e.world]
            self.worlds = [[dev[i] for i in w] for w in D.worlds(dev)]

    def frames(self, n):
        """-> the frames read in world n, and the kinds of their cells [frames, 81]."""
        if MAZE:                                                         # the frozen panel's frames and labels: 4: 65 steps or more ago; 2: within 8 steps; 1: never
            at = np.flatnonzero(self.z["cell_maze"] == n).reshape(-1, 81)
            label = self.z["cell_label"][at]
            return self.z["cell_t"][at[:, 0]], np.select([label == 2, (label == 4) & (self.z["cell_angle"][at] < 30), label == 4, label == 1], [0, 1, 4, 5], -1)
        kind = sorted_craftax(self.worlds[n])
        rng, pick = np.random.default_rng([7, n]), []
        for k, m in FRAMES.items():
            ok = np.flatnonzero((kind == KINDS.index(k)).sum(1) >= (1 if k == "revised" else 5))
            pick.append(rng.permutation(ok[ok >= 8])[:m])
        times = np.unique(np.concatenate(pick))
        return times, kind[times]


@torch.no_grad()
def read(path, out, few=None):
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg, tic = ck["cfg"], time.time()
    model = M.M0(cfg).to(DEV).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    split, rows = D.load_split(cfg), []
    with TR.autocast(DEV, cfg):
        reader = Reader(model, cfg, [e for e in split["monitor"] if MAZE or e.world])
        panel = Panel(split)
        worlds = panel.worlds
        for n in range(len(worlds)) if few is None else np.linspace(0, len(worlds) - 1, int(few)).astype(int):
            times, kind = panel.frames(n)
            w, st = life(model, cfg, worlds[n], [0, worlds[n][0].shard, worlds[n][0].slot])
            for i, t in enumerate(times):
                x, real, v = draw(model, cfg, w, st, int(t)), w["P"].p[0, t].float(), w["P"].v[0, t].float()
                true = coarse(w["c"]["frames"][0, t])
                off = lambda p: (reader(p, v) - true).square().mean(-1)
                rows.append(np.stack([np.full(81, n), np.full(81, t), kind[i], off(x[0]).mean(0).cpu(), off(x[1]).mean(0).cpu(), off(x[0, 0]).cpu(), off(x[1, 0]).cpu(), off(real).cpu(),
                                      (x[0] - real).square().mean((0, -1)).cpu(), (x[1] - real).square().mean((0, -1)).cpu()], 1).astype(np.float32))
            print(f"world {n + 1}/{len(worlds)}, {time.time() - tic:.0f} s", flush=True)
    rows = np.concatenate(rows)
    np.savez_compressed(out, rows=rows[rows[:, 2] >= 0], reader=reader.error, names=["world", "t", "kind", "own", "none", "own drawn", "none drawn", "real", "own code", "none code"])
    table(out)


def pull(z, k, column, minus=None):
    """Per world: the sums of a column over the cells of a kind, and their number."""
    r = z["rows"][z["rows"][:, 2] == k]
    ids = r[:, 0].astype(int)
    return np.bincount(ids, r[:, column], 200), np.bincount(ids, minlength=200)


def ratio(a, b, draws=4000):
    """sum a / sum b over worlds, with its 95% interval, whole worlds drawn again."""
    on = np.flatnonzero((a != 0) | (b != 0))
    i = on[np.random.default_rng(0).integers(len(on), size=(draws, len(on)))]
    return a.sum() / b.sum(), *np.percentile(a[i].sum(1) / b[i].sum(1), [2.5, 97.5])


def table(path):
    z = np.load(path)
    print(f"{path}: the reader's own error {float(z['reader']):.4f}\n{'':16s}{'cells':>9s}{'worlds':>8s}{'error, own memory':>20s}{'the real code':>15s}{'without memory, times larger':>34s}{'in codes, times larger':>28s}")
    for k, name in enumerate(KINDS):
        own, n = pull(z, k, 3)
        if n.sum() < 50:
            continue
        none, real, a, b = pull(z, k, 4)[0], pull(z, k, 7)[0], pull(z, k, 9)[0], pull(z, k, 8)[0]
        show = lambda r: f"{r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]"
        print(f"{name:16s}{n.sum():9d}{(n > 0).sum():8d}{own.sum() / n.sum():20.4f}{real.sum() / n.sum():15.4f}{show(ratio(none, own)):>34s}{show(ratio(a, b)):>28s}")


def compare(new, old):
    """Claim 1: is the new agent's error over 5% above the old one's? On the same cells of the same frames of the same worlds."""
    a, b = np.load(new), np.load(old)
    assert np.array_equal(a["rows"][:, :3], b["rows"][:, :3]), "not the same cells"
    print(f"{'':16s}{'cells':>9s}{'new / old, with memory':>32s}{'without it':>32s}{'drawn from pure noise':>32s}")
    for k, name in enumerate(KINDS):
        n = pull(a, k, 3)[1]
        if n.sum() < 50:
            continue
        r = [ratio(pull(a, k, c)[0], pull(b, k, c)[0]) for c in (3, 4, 5)]
        print(f"{name:16s}{n.sum():9d}" + "".join(f"{f'{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]':>32s}" for x in r) + ("   LOST (over 5%)" if r[0][1] > 1.05 else "   not over 5%" if r[0][2] < 1.05 else "   open"))


@torch.no_grad()
def foresee(path, out, few=None):
    """Claim 5. All along held-out worlds, how probable Mamba had held what came next: the reward, and whether the life ended. With its own world's memory; an agent with one way of
    asking also with another world's, of the same age (worlds go two by two, from the two halves of the list), and with nothing to ask."""
    ck = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    cfg, tic, rows = ck["cfg"], time.time(), []
    model = M.M0(cfg).to(DEV).eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    worlds, new = Panel(D.load_split(cfg)).worlds, hasattr(TR, "live")
    half = len(worlds) // 2
    names = ["own", "another world's", "none"] if new else ["own"]
    with TR.autocast(DEV, cfg):
        for n in np.linspace(0, half - 1, min(half, int(few or 2 * half) // 2)).astype(int):
            two = n, n + half
            seed = lambda i: [0, worlds[i][0].shard, worlds[i][0].slot]
            own = [life(model, cfg, worlds[i], seed(i), notes=False) for i in two]
            blank = model.denoiser.place.store(1, 16, DEV) if new else None
            if new:
                blank.t = 16
            for k, i in enumerate(two):
                every = [own[k][0]] + ([life(model, cfg, worlds[i], seed(i), notes=False, other=o)[0] for o in (own[1 - k][1], blank)] if new else [])
                c = own[k][0]["c"]
                r, end, on = c["reward"][0], c["terminated"][0], ~c["first"][0]
                got = []
                for w in every:
                    h = model.outcome.features(w["before"][0], None)
                    got += [model.outcome.reward_logp(h, r), F.logsigmoid(torch.where(end, 1., -1.) * -model.outcome.cont_logit(h, r).float())]
                L = len(r)
                rows.append(torch.stack([torch.full((L,), i, device=DEV), torch.arange(L, device=DEV), r, end, *got], 1)[on].float().cpu().numpy())
            print(f"worlds {len(rows)}, {time.time() - tic:.0f} s", flush=True)
    np.savez_compressed(out, rows=np.concatenate(rows), names=names)
    rules(out)


def rules(new, old=None):
    """Thousandths of a nat per step, next reward; whole worlds drawn again. Late: after half of a world (Craftax: step 1,265, as in 20261223_memory_read)."""
    a = np.load(new)
    r, names = a["rows"], [str(n) for n in a["names"]]
    late = 1265 if r[:, 1].max() > 2000 else r[:, 1].max() / 2
    b = None if old is None else np.load(old)["rows"]
    if b is not None:
        assert np.array_equal(r[:, :3], b[:, :3]), "not the same steps"

    def show(v, on):
        ids = r[on, 0].astype(int)
        s, c = np.bincount(ids, v[on]), np.bincount(ids)
        keep = np.flatnonzero(c)
        i = keep[np.random.default_rng(0).integers(len(keep), size=(4000, len(keep)))]
        return "{:+.1f} [{:+.1f}, {:+.1f}]".format(1000 * s.sum() / c.sum(), *(1000 * np.percentile(s[i].sum(1) / c[i].sum(1), [2.5, 97.5])))
    for k, what in enumerate(("the next reward", "whether life ends")):
        print(f"{new}: {what}, {len(np.unique(r[:, 0]))} worlds")
        for name, on in (("early", r[:, 1] < late), ("late", r[:, 1] >= late)):
            own = -r[:, 4 + k]
            print(f"  {name:6s} its loss {show(own, on)}" + "".join(f"; {n}: costs {show(-r[:, 4 + 2 * m + k] - own, on)}" for m, n in enumerate(names) if m) +
                  ("" if b is None else f"; less than today's by {show(-b[:, 4 + k] - own, on)}"))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("craftax", "maze")]
    {"read": read, "compare": compare, "table": table, "foresee": foresee, "rules": rules}[args[0]](*args[1:])
