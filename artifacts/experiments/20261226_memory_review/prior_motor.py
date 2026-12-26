"""CPU reference for the published first maze motor e85fcfc5. No learning or actions in the environment.
Equal observations, goals, rewards, fixations, candidates and teacher labels with the new legal-goal control.
"""

from pathlib import Path
import os, sys, time, gc, resource, copy, json
from types import SimpleNamespace
import numpy as np

D = Path(__file__).resolve().parent
R = D / "run"
ROOT = D.parents[2]
X = D.parent
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
sys.path[:0] = [
    str(X / "20261222_maze_3d"),
    str(X / "20261224_maze_motor"),
    str(X / "20261225_grown_together"),
    str(X / "20261223_writer_review"),
]
import torch
import torch.nn.functional as F
from saccade import model as M, data as DATA
from cpu import cpu
import motor as MO
import recall as RC
import world as W
import judge as J
import test_recall as TEST
from cue_design import PICK, data, Z

W.DEV = J.DEV = torch.device("cpu")
TEST.DEV = "cpu"
M.FunctionalMamba3.forward = cpu
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
T = time.monotonic()


def note(*items):
    print(
        round(time.monotonic() - T, 1),
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        *items,
        flush=True,
    )


def sightings(q, nodes, empty, key, val, src, where, spans, pair, quality, basis, ages, soft, length, *fresh):
    """Native score incl. the interpolated time basis, camera terms, quality, softmax+stick and the returned pair terms.
    Grouped implementation. Compute log survival with a double-precision segmented sum for the stick heads.
    """
    assert key.device.type == "cpu" and not fresh and pair.ndim == 2
    Q, H, P = q.shape
    C = len(q) // len(where)
    wide = 1 << pair.shape[1].bit_length()
    yy = torch.zeros_like(q, dtype=torch.float32)
    ss = torch.zeros(Q, H, wide)
    if len(src) == 0:
        return yy, ss
    s = src.long()
    item = torch.arange(len(q)).repeat_interleave(spans[:, 1])
    ncols = pair.shape[1]
    z = (q.float()[:, :, None] * nodes.float()[None]).sum(-1)
    fresh_score = torch.empty(len(src), H)
    for a in range(0, len(s), 16384):
        r = slice(a, a + 16384)
        j = item[r]
        stamp = s[r] // C
        tau = (where[j // C] - stamp).long().clamp(1, len(basis) - 1)
        left = (q[j].float() * key[s[r]].unflatten(1, (H, P)).float()).sum(-1)
        f = torch.cat([basis[tau, :ages], pair[r]], 1)
        right = (z[j, :, : ages + ncols] * f[:, None, :]).sum(-1)
        fresh_score[r] = (left + right) * (P**-0.5) + quality[stamp, None]
    start, lens = spans.long().T
    end = start + lens
    weights = torch.empty_like(fresh_score)
    if soft:
        u = fresh_score[:, :soft]
        maximum = empty[:, :soft].float().clone().scatter_reduce_(0, item[:, None].expand_as(u), u, "amax")
        sq = (u - maximum[item]).exp()
        norm = (empty[:, :soft] - maximum).exp().index_add_(0, item, sq)
        weights[:, :soft] = sq / norm[item]
    if soft < H:
        u = fresh_score[:, soft:]
        roll = F.pad(F.softplus(u.double()).cumsum(0), (0, 0, 1, 0))
        weights[:, soft:] = u.sigmoid() * torch.exp(-(roll[end[item]] - roll[1:]).float())
    for a in range(0, len(s), 24576):
        r = slice(a, a + 24576)
        j = item[r]
        yy.index_add_(0, j, weights[r, :, None] * val[s[r], None].float())
        a0 = F.pad(torch.cat([pair[r], torch.ones(len(j), 1)], 1), (0, wide - 1 - ncols))
        ss.index_add_(0, j, weights[r, :, None] * a0[:, None])
    return yy, ss


def store(mem, table, w1, b1, w2, b2, gain, shift, wk, wv):
    """Archive's test_recall.plain with bounded temporaries. Store head products once, as in the original motor."""
    idx = mem.idx
    point, pose, now, wave = mem.geometry
    mem.n, mem.table = idx.shape[1], table
    mem.key, mem.value = (torch.empty(*idx.shape, w.shape[0]) for w in (wk, wv))
    for a in range(0, len(idx), 4):
        r = slice(a, a + 4)
        at = idx[r].long().clamp(min=0)
        here = (point[at][..., :3] - pose[r, None, 9:]) @ pose[r, :9].view(-1, 3, 3).transpose(1, 2)
        ang = (here[..., None] * wave).flatten(-2)
        x = torch.cat(
            [
                ang.sin(),
                ang.cos(),
                here / 10,
                point[at][..., 3:].clamp(min=0.05).log(),
                ((now[r, None] - at // RC.S).clamp(min=0) + 1.0).log()[..., None],
            ],
            -1,
        )
        e = F.layer_norm(
            table[at][..., : RC.C] + F.linear(F.gelu(F.linear(x, w1, b1)), w2, b2), (RC.C,), gain, shift
        )
        mem.key[r] = F.linear(e, wk)
        mem.value[r] = F.linear(e, wv)
    return torch.zeros(())


def query(tok, mem, q, empty):
    ans = []
    # Measure the mass assigned to the actual and alternative targets without changing the predictions.
    measured = []
    for a in range(0, len(q), 8):
        r = slice(a, a + 8)
        ks = mem.key[r].unflatten(-1, (-1, RC.D)).transpose(1, 2)
        ex = mem.table[mem.idx[r].long().clamp(min=0), RC.C :]
        keys = torch.cat([ks, ex[:, None].expand(-1, q.shape[1], -1, -1)], -1)
        dots = (q[r] @ keys.mT).masked_fill(mem.idx[r, None, None] < 0, -torch.inf)
        probs = torch.cat([empty[r, ..., None], dots], -1).softmax(-1)[..., 1:]
        ans.append(probs @ mem.value[r].unflatten(-1, (-1, RC.D)).transpose(1, 2))
        if hasattr(mem, "stats"):
            measured.append(probs @ mem.stats[r, None])
    if measured:
        mem.reads.append(torch.cat(measured).transpose(1, 2).flatten(1, 2))
    return torch.cat(ans)


M.FU.Sightings.apply = staticmethod(sightings)
RC.Write.apply = staticmethod(store)
RC.Ask.apply = staticmethod(query)
native_context = M.place_context


def context(den, x, act, mem, *rest, **kw):
    return native_context(den, x, act, tuple(a.float() for a in mem), *rest, **kw)


M.place_context = context


def check():
    for n in (15, 168):
        idx, tb, geo, weights, rounds, _ = TEST.case(4, n, 100, 12, 1.0)
        ref = TEST.plain(idx, tb, geo, weights, rounds)
        mem = RC.Memories(idx, geo)
        tok = store(mem, tb, *weights)
        for (q, b), truth in zip(rounds, ref):
            torch.testing.assert_close(query(tok, mem, q, b), truth, atol=2e-6, rtol=1e-5)
    C, H, D1, A = 5, 4, 12, 6
    N = 30
    lens = torch.randint(0, 200, (N,))
    lens[0] = 0
    s = torch.stack([lens.cumsum(0) - lens, lens], -1)
    wh = torch.randint(13, 75, (N // C,))
    off = torch.cat(
        [torch.sort(torch.randint(0, int(wh[j // C] * C), (int(n),))).values for j, n in enumerate(lens)]
    )
    q = torch.randn(N, H, D1)
    u = torch.randn(H, 16, D1)
    k = torch.randn(75 * C, H * D1)
    v = torch.randn(75 * C, D1)
    empty = torch.randn(N, H)
    pair = torch.randn(len(off), 9)
    basis = torch.randn(80, 16)
    quality = torch.rand(75)
    y, ss = sightings(q, u, empty, k, v, off, wh, s, pair, quality, basis, A, 2, N // C)
    for j, (start, n) in enumerate(s.tolist()):
        if not n:
            assert y[j].abs().max() == 0 and ss[j].abs().max() == 0
            continue
        pick = torch.arange(start, start + n).flip(0)
        inds = off[pick]
        lag = wh[j // C] - inds // C
        modifiers = F.pad(torch.cat([basis[lag, :A], pair[pick]], 1), (0, 1))
        full = k[inds].view(n, H, D1) + torch.einsum("nf,hfd->nhd", modifiers, u)
        score = (q[j] * full).sum(-1) / np.sqrt(D1) + quality[inds // C, None]
        a = torch.cat([empty[j, None, :2], score[:, :2]], 0).softmax(0)[1:]
        b = score[:, 2:].sigmoid()
        weight = torch.cat([a, b * torch.cat([torch.ones_like(b[:1]), (1 - b).cumprod(0)[:-1]], 0)], 1)
        p = torch.cat([pair[pick], torch.ones(n, 1)], 1)
        torch.testing.assert_close(weight.T @ v[inds], y[j], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(weight.T @ p, ss[j, :, :10], atol=1e-5, rtol=1e-5)
    note("old motor and old world agree with literal attention")


def load():
    path = Path.home() / ".cache/saccade_runs/20261224_maze_motor/first/ckpt.pt"
    old = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    cfg = old["cfg"]
    assert old["update"] == 3000
    ck = torch.load(ROOT / cfg["world"]["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    world = W.World.__new__(W.World)
    world.cfg = ck["cfg"]
    world.m = M.M0(world.cfg).eval().requires_grad_(False)
    world.m.load_state_dict(ck["model"])
    world.P = world.cfg["data"]["context_prefix"]
    world.context = world.cfg["shortcut"]["context_signal"]
    assert world.P == 8
    # The first run used one projection broadcast to all tokens. Use its actual code for all work below.
    import subprocess, types

    src = subprocess.check_output(
        ["git", "show", "e85fcfc5:artifacts/experiments/20261224_maze_motor/motor.py"], cwd=ROOT
    )
    oldmodule = types.ModuleType("frozen_motor_e85fcfc5")
    exec(compile(src, "e85fcfc5/motor.py", "exec"), oldmodule.__dict__)
    mo = oldmodule.Motor(cfg, world.cfg).requires_grad_(False).eval()
    mo.load_state_dict(old["motor"])
    mo.entries = 8192
    note("loaded first", old["update"], cfg["world"]["checkpoint"], world.P)
    return world, mo, cfg


def journey(i, world, cue, rwd, colors):
    g, j = int(Z["g"][i]), int(Z["j"][i])
    ep = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    f = DATA.episode_fields(ep)
    assert f["episode_id"] == ep.key and f["split"] == "probe" and f["size"] == 15
    original = DATA.gather

    def record(*a, **kw):
        c = original(*a, **kw)
        c["felt"][0, :, -3:] = colors[cue]
        c["reward"][0] = rwd
        return c

    DATA.gather = record
    try:
        ev, st = J.life(world.m, world.cfg, [ep], [1, g, j])
    finally:
        DATA.gather = original
    assert np.array_equal(ev["c"]["action"][0, :-1].numpy(), Z["action"][i])
    DATA.shard.cache_clear()
    assert st.t == 1001 + 8

    # The earlier motor reads these extra columns in addition to the native world memory.
    def prefix(z, fill):
        return torch.cat([torch.full_like(z[:, :8], fill), z], 1)

    st.look = prefix(ev["P"].p.half(), 0)
    st.fine = prefix(ev["P"].g.half(), 0)
    st.fix = prefix(ev["c"]["fixation"].long(), 1)
    st.belief = prefix(ev["after"].half(), 0)
    note("history", i, st.t)
    return ev, st


def window(world, w, ts, a):
    P = world.P
    j = torch.arange(a - P, a + 64)
    c = {**{n: v[:, j] for n, v in w["c"].items() if n != "frames"}, "valid": (j >= 0)[None]}
    den = world.m.denoiser
    row = j[None] + P
    st = copy.copy(ts)
    st.t = P + a + 64
    curr = M.PlaceRun(den.place, st, torch.zeros_like(row), row, c["position"], c["world"], c["episode"], st.t)
    mem = (world.m.belief.memory(w["before"][:, j]), w["record"][:, j])
    with W.Listen() as tap:
        M.place_context(
            den,
            tuple(z[:, j] for z in w["P"].parts()),
            c["prev_action"],
            mem,
            c["fixation"],
            c["episode"],
            c["valid"],
            c["position"],
            curr,
            world.cfg,
            torch.Generator().manual_seed(a),
        )
    obs = world.keys(tap.heard, c)
    now = row[:, P:]
    start = (st.world[:, None, : st.t] == c["world"][:, P:, None]).int().argmax(-1)
    assert (start == P).all()
    seen = W.Seen(
        *obs,
        w["before"][:, j[P:]].float(),
        w["after"][:, j[P:]].float(),
        now,
        start,
        c["position"][:, P:],
        M.NT + den.K,
    )
    return seen, st


def act(world, mo, ev, st, m, labels, xy, i, a, first, template, alt_template):
    s, p = window(world, ev, st, a)
    torch.manual_seed(a)
    memory = mo.remember(s, p, False)
    me = memory[1]
    good = me.idx >= 0
    ind = me.idx.long().clamp(min=0)
    fr, cell = ind // 81, ind % 81
    assert torch.all((fr < s.row.flatten()[:, None]) | ~good)
    px = torch.tensor(labels)[(fr - 8).clamp(min=0), cell]
    o, h = (torch.as_tensor(m[name][a : a + 64])[:, None] for name in ("goal", "other"))
    src = st.point[0, fr, cell]

    def ball(obj):
        return (
            ((src[:, :, :2] - torch.tensor(xy)[obj]).norm(dim=2) < 0.62)
            & (src[:, :, 2] > 0.08)
            & (src[:, :, 3] < 95.0)
        )

    me.stats = torch.stack(
        [good, good & (px == 1 + o), good & (px == 1 + h), good & ball(o), good & ball(h)], -1
    ).float()
    expected = np.load(R / f"probe1_{i}_{a}.npz")
    offers = me.stats.sum(1).numpy()
    np.testing.assert_array_equal(offers, expected["eligible_count"][:, :5])
    mo.remember = lambda *args, **kw: memory

    def run(goal, swap=None):
        # Exchange only the literal visual template at all four query rounds, retaining the current goal in
        # the direct input to the motor and the beliefs. Reverse the roles for the direct-only intervention.
        hooks = []

        def pre(_m, inp):
            args = list(inp)
            given = args[3].clone()
            new = mo.look(swap).flatten(0, 1)
            given[:, :, : new.shape[-1]] = new[:, None]
            args[3] = given
            return tuple(args)

        me.reads = []
        if swap is not None:
            for l in mo.asks.values():
                hooks.append(l.register_forward_pre_hook(pre))
        try:
            y = mo(s, p, goal)[0][0]
        finally:
            for h in hooks:
                h.remove()
        assert len(me.reads) == 4 and torch.isfinite(y).all()
        return y.numpy(), torch.stack(me.reads, 1).numpy()

    ans = {}
    ans["scores"], ans["attention"] = run(template)
    if first:
        y, _ = run(template, template)
        np.testing.assert_allclose(y, ans["scores"], rtol=1e-6, atol=1e-6)
    if alt_template is not None:
        ans["cue"], ans["cue_attention"] = run(template, alt_template)
        ans["direct"], ans["direct_attention"] = run(alt_template, template)
    del mo.remember
    return ans


@torch.no_grad()
def main():
    torch.manual_seed(504)
    check()
    world, mo, cfg = load()
    letters = json.loads((D / "legal.json").read_text())
    plan = np.load(D / "legal.npz")
    done = 0
    for ii in PICK:
        i = int(ii)
        if not letters[str(i)]["second"]:
            continue
        f = letters[str(i)]
        m, windows, ids, xy, colors = data(i)
        pic = world.picture(torch.tensor(colors).float(), cfg["motor"]["goal_depths"])
        seq = plan[f"{i}_sequence"].astype(int)
        initial = np.r_[m["goal"], m["goal"][-1]].astype(int)
        y = np.r_[0, Z["reward"][i]].astype(np.float32)
        new = plan[f"{i}_rewards"]
        assert np.array_equal(initial[: f["start"]], seq[: f["start"]])
        assert np.array_equal(y[: f["end"]], new[: f["end"]])
        assert pic.shape == (6, 16)
        assert np.max(colors) <= 1.0
        paths = [(int(a), R / f"legal1_{i}_{a}.npz") for a in windows if (R / f"legal1_{i}_{a}.npz").exists()]
        assert sum(np.load(d)["strict"].sum() for a, d in paths) == f["count"]
        for k, (tag, cue, rew) in enumerate((("own", initial, y), ("swapped", seq, new))):
            need = [
                (a, x, R / f"prior_{tag}_{i}_{a}.npz")
                for a, x in paths
                if not (R / f"prior_{tag}_{i}_{a}.npz").exists()
            ]
            if not need:
                continue
            ev, st = journey(i, world, cue, rew, colors)
            for a, sched, path in need:
                cur = pic[cue[a : a + 64]][None]
                other = pic[seq[a : a + 64]][None] if not k else None
                v = act(world, mo, ev, st, m, ids, xy, i, a, done == 0, cur, other)
                ok = np.load(sched)["strict"]
                if k:
                    base = np.load(R / f"prior_own_{i}_{a}.npz")
                    before = np.arange(a, a + 64) < f["start"]
                    if before.any():
                        err = np.max(abs(v["scores"][before] - base["scores"][before]))
                        note("causal prefix", err)
                        assert err < 0.002
                with path.with_suffix(".partial").open("wb") as fp:
                    np.savez_compressed(fp, **v)
                path.with_suffix(".partial").replace(path)
                done += 1
                note(
                    "saved",
                    i,
                    tag,
                    a,
                    ok.sum(),
                    np.mean(v["scores"].argmax(1)[ok] == m["altcmd" if k else "goalcmd"][a : a + 64][ok])
                    if ok.any()
                    else "-",
                )
            del ev, st
            gc.collect()
        if "smoke" in sys.argv:
            break
    assert not torch.cuda.is_initialized()
    note("done")


if __name__ == "__main__":
    main()
