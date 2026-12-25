"""Was this look worth more later than another one would have been? The estimate that training could make almost for free, against the measurement.

A look changes what is stored of its frame: the values, and whether a cell is marked as looked at. Every later prediction that reads the store has
a gradient with respect to what is stored; summed over them all, d. So had another look been taken, the later error should have changed by about
<d, what would have been stored instead - what was>.

    estimate      one backward pass over the later frames gives d for every look at once (training makes that pass anyway); one more pass of the writer,
                  with another look at every frame, gives what would have been stored
    measurement   for one frame: its look alone is swapped, its stretch of the memory written again, and the later frames drawn again

Only the way through the place memory counts here: Mamba's belief is held. The finished maze world, probe mazes (never trained on), uniform looks, the
alternative uniform too. Later frames: WINDOWS of them, their coarse picture from noise at two levels. AWAY: only cells out of view for that long.

    PYTHONPATH=../20261222_maze_3d DEVICE=cuda [AWAY=65] python -P credit.py OUT.npz MAZE [MAZE ...]
"""
import os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "20261222_maze_3d")]
import answers as A
from saccade import data as D, model as M, train as TR

A.DEV = DEV = torch.device(os.environ.get("DEVICE", "cpu"))
CODES = Path.home() / ".cache/saccade_runs/20261223_maze_object_test/codes-maze10"
WINDOWS, LEVELS, LOOKS, CHUNK = 24, (0, 4), 24, 64
AWAY = int(os.environ.get("AWAY", 0))


def read(mem, s, x, store, index, *fresh):
    """PlaceMemory.read by its definition, over ragged lists of sightings; differentiable in the stored values."""
    assert not fresh
    src, where, spans, pair = index
    S, src = len(store.slots), src.long()
    q = mem.query(x[:, :, store.slots].float().flatten(0, 2)).view(-1, mem.H, mem.hd)
    ask = torch.repeat_interleave(torch.arange(len(q), device=q.device), spans[:, 1].long())
    age = (where.long()[ask // S] - src // S).clamp(1, len(mem.clock_basis) - 1)
    ages, back = age.unique(return_inverse=True)
    clock = mem.clock(ages.float().log()[:, None])[back].view(-1, mem.H, mem.hd)
    kept = store.key.flatten(0, 2)[src].float().view(-1, mem.H, mem.hd) + clock + torch.einsum("nf,fhd->nhd", pair, mem.pair)
    z = (kept * q[ask]).sum(-1) / mem.hd ** 0.5 + store.quality.flatten()[src // S][:, None]
    a, b, empty, one = z[:, :mem.soft], z[:, mem.soft:], mem.miss(q.flatten(1))[:, :mem.soft], ask[:, None]
    top = torch.maximum(empty, torch.full_like(empty, -torch.inf).scatter_reduce(0, one.expand_as(a), a, "amax")).detach()
    e = (a - top[ask]).exp()
    soft = e / ((empty - top).exp().scatter_add(0, one.expand_as(e), e))[ask]
    run = F.softplus(b).double().cumsum(0)
    end = run[(spans[:, 0] + spans[:, 1] - 1).clamp(min=0).long()]
    w = torch.cat([soft, torch.sigmoid(b) * torch.exp(run - end[ask]).float()], 1)
    val = store.value[s].flatten(0, 2)[src].float()
    zero = lambda n: torch.zeros(len(q), mem.H, n, device=q.device)
    at = ask[:, None, None]
    y = zero(mem.c).scatter_add(0, at.expand(-1, mem.H, mem.c), w[..., None] * val[:, None])
    seen = zero(pair.shape[1] + 1).scatter_add(0, at.expand(-1, mem.H, pair.shape[1] + 1), w[..., None] * F.pad(pair, (0, 1), value=1.)[:, None])
    return mem.turned(y, seen, s).view(*x.shape[:2], S, mem.c)


def main():
    M.PlaceMemory.read = read
    ck = torch.load(HERE.parents[2] / "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True)
    cfg, model = ck["cfg"], M.M0(ck["cfg"])
    model.load_state_dict(ck["model"])
    model.to(DEV).eval().requires_grad_(False)
    den, P, k, tc = model.denoiser, A.P, model.denoiser.k_max, cfg["shortcut"]["context_signal"]
    probe, rows, every = D.load_split(cfg)["probe"], [], []

    def write(st, c, Pe, record, bp, a, seed):
        """The store's rows of frames a to a + CHUNK, written over (answers.py, write; here each stretch has its own noise)."""
        L = c["first"].shape[1]
        j = torch.arange(a - P, min(a + CHUNK, L), device=DEV)
        ok, j = (j[None] >= 0).expand(2, -1), j.clamp(min=0)
        st.t = P + a
        cc = {**{q: c[q][:, j] for q in ("position", "episode", "world", "first", "prev_action", "fixation")}, "valid": ok}
        run = den.place.run(st, M.Percept(*(z[:, j[P:]] for z in (*Pe.parts(), Pe.fix))), cc, P)
        z = tuple(q[:, j].float() for q in Pe.parts())
        z = M.context_noise(z, tc / k, torch.Generator(DEV).manual_seed(seed + a))
        code = torch.full(ok.shape, M.shortcut_code(tc, k.bit_length() - 1, k), device=DEV)
        den(z, code, cc["prev_action"], (model.belief.memory(bp[:, j]), record[:, j]), cc["fixation"], cc["episode"], ok, cc["position"], run)
        st.t = P + min(a + CHUNK, L)
    for n in map(int, sys.argv[2:]):
        pair, m, gen = probe[n - n % 2:n - n % 2 + 2], n % 2, torch.Generator(DEV).manual_seed(n)
        with torch.no_grad():
            c, Pe, _, record = A.encode(model, pair)
            record = record.float().to(DEV)
            names = [D.episode_fields(e)["episode_id"].split(":")[1:] for e in pair]
            bp = torch.stack([torch.from_numpy(np.load(CODES / f"{g}-{j}.npz")["belief"]).float() for g, j in names]).to(DEV)
            T = c["first"].shape[1]
            other = torch.randint(1, 8, (2, T, 2), generator=gen, device=DEV)
            g = torch.cat([model.perception.sharp(M.crop(c["frames"][:, a:a + 64], other[:, a:a + 64]).flatten(0, 1)).unflatten(0, (2, -1)) for a in range(0, T, 64)], 1)
            c2, Pe2 = {**c, "fixation": other}, M.Percept(Pe.p, g, Pe.v, other)
            stores = []
            for cc, pp in ((c, Pe), (c2, Pe2)):
                st = den.place.store(2, P + T, DEV, blank=P)
                st.value, st.key = st.value.float(), st.key.float()
                for a in range(0, T, CHUNK):
                    write(st, cc, pp, record, bp, a, 1000 * n)
                stores.append(st)
        st, alt = stores
        value, key = st.value.clone(), st.key.clone()
        ask, held = A.Asker(model, cfg, c, Pe, record, bp, st), []
        times = torch.linspace(80, T - 1, WINDOWS, device=DEV).long()
        for t in times.split(2):                                          # each window's facts and candidates, once
            rep = t.repeat_interleave(len(LEVELS))
            lane = torch.full((len(rep),), m, device=DEV)
            w = ask.window(lane, rep)
            z, s = ask.noised(w, torch.tensor(LEVELS, device=DEV).float().repeat(len(t)), torch.Generator(DEV).manual_seed(int(t[0])), same=len(LEVELS))
            run = M.PlaceRun(den.place, st, lane[:, None].expand(-1, P + 1), w["row"], w["position"], torch.ones_like(w["row"]), torch.ones_like(w["row"]), st.t)
            src, where, spans, _ = run.index
            newest = where.long().repeat_interleave(81) - src.long()[(spans[:, 0] + spans[:, 1] - 1).clamp(min=0).long()] // 81
            away = ((spans[:, 1] > 0) & (newest >= AWAY)).view(len(rep), P + 1, 81)[:, -1]
            held.append((t, rep, w, z, M.shortcut_code(s.long(), ask.e, k), run, away.float()))

        def later(after=0, grad=False):
            """The later frames' errors [windows, levels], reading the store as it stands; those of windows before frame `after`: nan."""
            out = []
            for t, rep, w, z, code, run, away in held:
                if int(t.max()) <= after:
                    out.append(torch.full((len(t), len(LEVELS)), torch.nan, device=DEV))
                    continue
                run.reads = {}
                x = den(z, code, w["prev_action"], (model.belief.memory(w["belief"]), w["record"]), w["fixation"], w["episode"], w["valid"], w["position"], run)[0]
                e = (x[:, -1].float() - Pe.p[m, rep].float()).square().mean(2).mul(away).sum(1).view(len(t), -1)
                if grad:
                    e.sum().backward()
                out.append(e.detach())
            return torch.cat(out)
        tic = time.time()
        st.value, st.key = value.clone().requires_grad_(), key.clone().requires_grad_()
        full = later(grad=True)
        guess = ((st.value.grad * (alt.value - value))[:, m, P:P + T].sum((0, 2, 3)) + (st.key.grad * (alt.key - key))[m, P:P + T].sum((1, 2)))   # the look's worth over the other's
        once, total = time.time() - tic, float(full.sum())
        every.append(torch.stack([torch.full((T,), n), torch.arange(T), guess.cpu() / total], 1))
        some = guess.nonzero()[:, 0]
        tic = time.time()
        for t in some[torch.randperm(len(some), generator=gen, device=DEV)[:LOOKS]].tolist():
            with torch.no_grad():
                st.value, st.key = value.clone(), key.clone()
                fix, g1 = c["fixation"].clone(), Pe.g.clone()
                fix[m, t], g1[m, t] = other[m, t], g[m, t].to(g1.dtype)
                write(st, {**c, "fixation": fix}, M.Percept(Pe.p, g1, Pe.v, fix), record, bp, t - t % CHUNK, 1000 * n)
                st.t = P + T
                rows.append((n, t, float(guess[t]) / total, float((later(after=t) - full).nansum()) / total))
        r = 100 * np.array([q for q in rows if q[0] == n])[:, 2:]
        e = 100 * every[-1][:, 2].numpy()
        print(f"maze {n}, {int(sum(h[-1].sum() for h in held)) // len(LEVELS)} later cells: correlation {np.corrcoef(r[:, 0], r[:, 1])[0, 1]:.3f}, slope {np.polyfit(r[:, 0], r[:, 1], 1)[0]:.2f}, "
              f"same sign {100 * (np.sign(r[:, 0]) == np.sign(r[:, 1])).mean():.0f}%; measured worths from {r[:, 1].min():.2f} to {r[:, 1].max():.2f}% of the later error; over all looks the choice "
              f"moves {np.abs(e).sum():.1f}%, a tenth of them {100 * np.sort(np.abs(e))[::-1][:len(e) // 10].sum() / np.abs(e).sum():.0f}% of that; {once:.1f} s for every look, {(time.time() - tic) / LOOKS:.1f} s to measure one", flush=True)
        np.savez(sys.argv[1], looks=np.array(rows), every=torch.cat(every).numpy())


if __name__ == "__main__":
    main()
