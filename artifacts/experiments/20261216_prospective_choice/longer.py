"""Larger independently keyed repeated-choice test on a fixed early start. No action labels after the cut."""

import sys
import time
from types import SimpleNamespace
from .lab import D, M, T, torch, np, save, data, write, OUT, W, measure, make
from .panels import CTRL
from .decide import SEEDS, Planner
from .aligned import Aligned
from saccade.eval.ap1 import Evaluation, sample_fixation
import jax
import jax.numpy as jnp

dev = torch.device("cuda")
night = "--night" in sys.argv
at = 176 if night else 64
stub = "night" if night else "early"
shift = 70000000 if night else 0
methods = ("visible", "address", "sight", "store")


def gen(seed):
    return torch.Generator(device=dev).manual_seed(int(seed))


def gather(m, eps, tape, starts, ids, seed):
    n = len(ids)
    recs = [[(int(e), i + 1, j, *tape[starts[e] + j]) for j in range(at + 1)] for i, e in enumerate(ids)]
    c = T.tensors(D.gather(eps, recs, sensor=m.cfg["memory"]["sensor"]), dev)
    parts = [
        m.perception(c["frames"][:, j : j + 32], c["fixation"][:, j : j + 32]) for j in range(0, at + 1, 32)
    ]
    obs = M.Percept(*(torch.cat(v, 1) for v in zip(*[x.parts() for x in parts])), c["fixation"])
    prior, rs = m.record.scan(obs.p, c["first"], m.record.zero(n, dev))
    b = m.belief
    tok = b.tokens(b.percept_embed(obs, rs), c["reward"], c["terminated"], c["action"])
    y, carry = b(tok[:, :-2], b.initial(n, dev))
    bp = y[:, 1::2]
    memory = b.memory(torch.cat([torch.zeros_like(bp[:, :1]), bp], 1))
    uid = c["episode"][:, -1:]
    bank = M.PlaceStream(m.denoiser.place, n, dev)
    kv = m.denoiser.new_cache()
    for j in range(at + 1):
        sl = slice(j, j + 1)
        pos = c["position"][:, sl]
        fix = obs.fix[:, sl]
        bank.read(pos, c["ts"][:, sl], uid, fix)
        kv = M.context_pass(
            m.denoiser,
            tuple(z[:, sl] for z in obs.parts()),
            c["prev_action"][:, sl],
            (memory[:, sl], prior[:, sl]),
            fix,
            kv,
            m.cfg,
            gen(seed + j),
            place=bank,
            pos=pos,
        )
    return SimpleNamespace(
        bank=bank,
        kv=kv,
        uid=uid,
        ts=c["ts"][:, -1:].clone(),
        pos=pos,
        fix=fix,
        p=obs.p[:, -1],
        g=obs.g[:, -1],
        v=obs.v[:, -1],
        record=rs[:, -1:].clone(),
        prior=prior[:, -1:].clone(),
        prev=c["prev_action"][:, -8:].clone(),
        before=carry,
        tok=tok[:, -2:-1].clone(),
        frame=c["frames"][:, -1].cpu().numpy(),
    )


def planner_inputs(m, z, geo, arm):
    bank = z.bank
    now = torch.cat([x[:, 0, :81] for x in bank.reads.values()], -1)
    # At the cut and after each context commit the current read remains available.
    belief = m.belief(z.tok, z.before)[0][:, 0]
    d = dict(
        b=belief,
        record=m.denoiser.record_read(z.prior[:, 0]),
        g=z.g,
        p=z.p,
        v=z.v,
        fix=z.fix,
        prev=z.prev,
        current=now,
    )
    if arm in ("visible", "address"):
        d["route"] = z.p[:, geo["sensor"]] * geo["visible"][None, :, :, None]
    if arm in ("address", "store"):
        disp = geo["emp"][geo["ctrl"][:, :4]].cumsum(1)

        def fetch(position):
            snap = bank.fork()
            snap.pending = []
            support, aligned = bank.mem.route(
                snap.seen, z.uid, z.ts, position, torch.ones_like(z.ts, dtype=torch.bool)
            )
            flag = support.expand(-1, 81).clone()
            if aligned is not None:
                flag[aligned.lane, aligned.dst] = True
            snap.read(position, z.ts, z.uid, z.fix)
            return torch.cat([x[:, 0, :81] for x in snap.reads.values()], -1), flag

        if arm == "store":
            views = []
            for offset in disp[:, 3]:
                a, f = fetch(z.pos + offset)
                views.append(torch.cat([a, f[..., None].float()], -1))
            d["field"] = torch.stack(views, 1)
        else:
            targets = []
            flags = []
            for j in range(len(disp)):
                cells = []
                support = []
                dest = geo["address"][geo["ctrl"][j, 3]]
                for step in (2, 3):
                    a, f = fetch(z.pos + disp[j, step])
                    cells.append(a[:, dest])
                    support.append(f[:, dest])
                targets.append(torch.stack(cells, 1))
                flags.append(torch.stack(support, 1))
            d.update(target=torch.stack(targets, 1), match=torch.stack(flags, 1))
    return {k: v.half() if v.is_floating_point() else v for k, v in d.items()}


def see(m, eye, z, a, frame, r, dead, step, seed):
    b = m.belief
    y, z.before = b(torch.cat([z.tok, b.action(a[:, None])], 1), z.before)
    bp = y[:, 1:2]
    memory = (b.memory(bp), z.record)
    z.pos = z.pos + step[:, None]
    z.ts = z.ts + 1
    z.bank.read(z.pos, z.ts, z.uid, torch.ones_like(z.pos))
    p, v = m.perception.periphery(frame[:, None])
    rng = gen(seed)
    pc, vc = M.context_noise((p, v), eye.context / m.denoiser.k_max, rng)
    fix = sample_fixation(
        eye,
        pc,
        vc,
        a[:, None],
        memory,
        torch.rand((len(a), 1), generator=rng, device=dev, dtype=torch.float64),
        z.pos,
    )
    g = m.perception.sharp(M.crop(frame[:, None], fix).flatten(0, 1))[:, None]
    z.kv = M.context_pass(
        m.denoiser, (p, g, v), a[:, None], memory, fix, z.kv, m.cfg, gen(seed + 1), place=z.bank, pos=z.pos
    )
    z.prior, z.record = m.record.scan(p, torch.zeros_like(z.uid, dtype=torch.bool), z.record[:, 0])
    h = b.percept_embed(M.Percept(p, g, v, fix), z.record)
    z.tok = b.tokens(h, r[:, None], dead[:, None], a[:, None])[:, :1]
    z.p, z.v, z.g, z.fix = p[:, 0], v[:, 0], g[:, 0], fix
    z.prev = torch.cat([z.prev[:, 1:], a[:, None]], 1)


def audit_start(state, indices, diff, start):
    from .lab import S
    from craftax.craftax_classic.constants import BlockType

    assert diff.max() <= 1 and np.count_nonzero(diff) <= len(indices) * 12
    inv = state.inventory
    maps = np.pad(
        np.asarray(state.map), ((0, 0), (4, 4), (4, 4)), constant_values=BlockType.OUT_OF_BOUNDS.value
    )
    view = np.stack(
        [maps[i, u + 1 : u + 8, v : v + 9] for i, (u, v) in enumerate(np.asarray(state.player_position))]
    )
    facts = dict(
        view=view,
        pos=state.player_position,
        dir=state.player_direction,
        sleep=state.is_sleeping,
        light=state.light_level,
        ach=state.achievements,
        inv=np.stack([np.asarray(getattr(inv, k)) for k in inv.__dataclass_fields__], 1),
        body=np.stack([state.player_health, state.player_food, state.player_drink, state.player_energy], 1),
    )
    for kind in ("zombies", "cows", "skeletons", "arrows"):
        for k, field in [("m", "mask"), ("p", "position"), ("cd", "attack_cooldown"), ("hp", "health")]:
            facts[kind + "_" + k] = getattr(getattr(state, kind), field)
    with np.load(S.LABELS / "s0_dev_labels.npz") as z:
        for k, v in facts.items():
            np.testing.assert_array_equal(z["s_" + k][indices], np.asarray(v))
    print(
        "full S0 state verified", start, len(facts), int(diff.max()), int(np.count_nonzero(diff)), flush=True
    )
    save(
        stub + "_pixels_" + str(start),
        indices=indices,
        where=np.argwhere(diff),
        max_error=diff.max(),
        fields=len(facts),
    )


def sim():
    rp = D.RP
    env, params, _, _, render = rp.env_and_render()

    def one(key, state, cmd):
        _, u, r, end, _ = env.step(key, state, cmd, params)
        return u, render(u), r, end, u.player_position - state.player_position

    return jax.jit(jax.vmap(one)), jax.jit(jax.vmap(render))


@torch.no_grad()
def run(smoke):
    m, cfg, sp = make()
    eps = sp["dev"]
    ck = torch.load(W / "ckpt_10.pt", map_location="cpu", weights_only=False, mmap=True)
    eye = Evaluation(ck, OUT / "unused", True, dev).rollout(m)
    geo = {k: torch.tensor(v, device=dev) for k, v in data("geometry").items()}
    geo["ctrl"] = torch.tensor(CTRL, device=dev)
    nets = {}
    for key in methods:
        tag, cls = ("fit", Planner) if key in ("address", "visible") else ("align", Aligned)
        nets[key] = []
        for seed in SEEDS:
            net = cls(key)
            net.load_state_dict(
                torch.load(OUT / f"{tag}_{key}_{seed}.pt", map_location="cpu", weights_only=True)["state"]
            )
            nets[key].append(net.to(dev).eval().requires_grad_(False))
    valid = np.where(np.array([e.T for e in eps]) > at)[0]
    tape = np.load(W / "s1/results.samples.npz")["gaze_history"]
    offset = D.frame_offsets(eps)
    tick, render = sim()
    size = 16
    print("games", len(valid), flush=True)
    for start in range(0, len(valid), size):
        name = f"{stub}{start:04d}"
        if (
            (OUT / (name + ".npz")).exists()
            and not smoke
            and not ("--verify-first" in sys.argv and start == 0)
        ):
            continue
        then = time.time()
        idx = valid[start : start + size]
        n = len(idx)
        base = gather(m, eps, tape, offset, idx, 20161216 + shift + 1000 * start)
        initial = jax.tree.map(
            lambda *xs: jnp.stack(xs), *[D.RP.advance_to(eps[e].shard, eps[e].slot, at) for e in idx]
        )
        pixels = np.asarray(render(initial))
        delta = np.abs(pixels.astype(int) - base.frame.astype(int))
        if delta.any():
            audit_start(initial, offset[idx] + at, delta, start)

        steps = 10 if smoke else 25
        keys = jax.random.split(jax.random.PRNGKey(230511 + shift + start), steps * n).reshape(steps, n, 2)
        result = dict(ep=idx)
        for arm in methods + (("repeat",) if smoke else ()):
            key = "store" if arm == "repeat" else arm
            z = SimpleNamespace(**{**vars(base), "bank": base.bank.fork()})
            state = initial
            out = []
            for j in range(steps):
                if j % 5 == 0:
                    d = planner_inputs(m, z, geo, key)
                    score = torch.stack(
                        [net(d, torch.arange(n, device=dev))[:, :, 0] for net in nets[key]]
                    ).mean(0)
                    cmd = geo["ctrl"][score.argmax(-1)]
                a = cmd[:, j % 5]
                state, frame, r, dead, delta = tick(
                    keys[j], state, jnp.array(a.cpu().numpy(), dtype=jnp.int32)
                )
                frame, r, dead, delta = [
                    torch.as_tensor(np.array(x), device=dev) for x in (frame, r, dead, delta)
                ]
                out.append((a, r, dead, delta, z.fix[:, 0]))
                if j + 1 < steps:
                    see(m, eye, z, a, frame, r, dead, delta, 23061100 + shift + start * 100 + 3 * j)
            for label, col in zip(("action", "reward", "dead", "delta", "look"), zip(*out)):
                x = torch.stack(col, 1).cpu().numpy()
                if arm == "repeat":
                    np.testing.assert_array_equal(x, result[key + "_" + label])
                result[arm + "_" + label] = x
        print(start, round(time.time() - then, 1), torch.cuda.max_memory_allocated() / 2**30, flush=True)
        if smoke:
            return
        if "--verify-first" in sys.argv and start == 0:
            seen = data(name)
            for field, arr in result.items():
                np.testing.assert_array_equal(arr, seen[field])
            print("same first batch", flush=True)
        else:
            save(name, **result)
        del z, base, d, out

    report()


def report():
    from .panels import episodes

    files = sorted(OUT.glob(stub + "????.npz"))
    pieces = [dict(np.load(f)) for f in files]
    z = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    exp = np.where(np.array([e.T for e in episodes(True)]) > at)[0]
    ep = z["ep"]
    np.testing.assert_array_equal(exp, ep)
    scores = {}
    results = {}
    for m in methods:
        done = z[m + "_dead"]
        mask = (done.cumsum(1) - done) == 0
        r = z[m + "_reward"] * mask
        discounted = r * 0.997 ** np.arange(25)
        scores[m] = dict(
            total=discounted.sum(1),
            reward=r.sum(1),
            death=done.any(1),
            movement=(z[m + "_delta"].any(-1) & mask).sum(1),
            positive=(r > 0.49).sum(1),
            damage=np.minimum(r, 0).sum(1),
            first=discounted[:, :5].sum(1),
            later=discounted[:, 5:].sum(1),
        )
    for k, ref in [("address", "visible"), ("store", "sight"), ("store", "visible")]:
        row = {field: measure(ep, xx, y=scores[ref][field]) for field, xx in scores[k].items()}
        results[k + "_vs_" + ref] = row
        print(k, ref, row["total"])
    write(stub, results)
    save(stub, **z)


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        run("--check" in sys.argv)
