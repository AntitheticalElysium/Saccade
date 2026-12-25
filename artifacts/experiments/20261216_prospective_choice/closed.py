"""Real interaction at all 192 cached full-history origins. No planned reward or simulator labels at decision time."""

from .lab import np, torch, write, save, OUT, PAST, read, data, M, measure
from .decide import Planner, SEEDS
from .panels import CTRL
from saccade.eval.ap1 import sample_fixation
from importlib import import_module
import jax
import jax.numpy as jnp
import sys
import time

H = import_module("artifacts.experiments.20261216_aw1_readouts.starts")
C = H.C
R = H.R


def simulator():
    env, params, _, _, render = C.D.RP.env_and_render()

    def tick(key, s, a):
        _, next_state, r, d, _ = env.step(key, s, a, params)
        return next_state, render(next_state), r, d, next_state.player_position - s.player_position

    return jax.jit(jax.vmap(tick)), jax.jit(jax.vmap(render))


def start(m, d, table, group):
    st, take = H.restore(m, PAST / f"prefix{group:03d}.pt")
    rows = table[take]
    n = len(rows)
    b = m.belief
    length = rows[:, 1].max()
    carry = b.initial(n, "cpu")
    record = m.record.zero(n, "cpu")
    for lo in range(0, length, 32):
        hi = min(length, lo + 32)
        recs = [
            [
                (int(e), k + 1, int(j), *d.tape[d.starts[e] + j]) if j >= 0 else None
                for j in np.arange(lo, hi) - length + count
            ]
            for k, (e, count) in enumerate(rows)
        ]
        c = C.T.tensors(C.D.gather(d.ep, recs, sensor="artifacts/eda/s0"), "cpu")
        ob = m.perception(c["frames"], c["fixation"])
        rin, after = m.record.scan(ob.p, c["first"], record)
        record = after[:, -1].clone()
        tokens = b.tokens(b.percept_embed(ob, after), c["reward"], c["terminated"], c["action"])
        cuts = [0] + [int(j) for j in torch.where(c["first"].any(0))[0] if j > 0] + [hi - lo]
        for left, right in zip(cuts, cuts[1:]):
            carry = C.GR.reset_carry(carry, c["first"][:, left])
            # Do not inject the recorded decision at the cut. Carry ends BEFORE reading the latest percept.
            last = right - int(hi == length and right == hi - lo)
            if left < last:
                _, carry = b(tokens[:, 2 * left : 2 * last], carry)
    st.tok = tokens[:, -2:-1].clone()
    st.before = carry
    st.b_check = b(st.tok, carry)[0][:, 0]
    assert (st.b - st.b_check).abs().max() < 0.002
    st.b = st.b_check
    st.prior = rin[:, -1:].clone()
    torch.testing.assert_close(st.record[:, 0], record, rtol=0.001, atol=0.001)
    st.g = ob.g[:, -1]
    st.fix = ob.fix[:, -1]
    st.recent = torch.tensor(
        np.stack([C.D.episode_fields(d.ep[e])["actions_taken"][t - 9 : t - 1].numpy() for e, t in rows])
    ).long()
    st.ts = torch.tensor(rows[:, 1:]) - 1
    st.uids = st.bank.uid[:, None].clone()
    states = [C.D.RP.advance_to(d.ep[e].shard, d.ep[e].slot, int(t - 1)) for e, t in rows]
    state = jax.tree.map(lambda *x: jnp.stack(x), *states)
    return st, state, take, c["frames"][:, -1]


def query(z, pose):
    b = z.bank.fork()
    b.pending = []
    ok, a = b.mem.route(b.seen, z.uids, z.ts, pose, torch.ones_like(z.ts, dtype=torch.bool))
    support = ok.expand(-1, 81).clone()
    if a is not None:
        support[a.lane, a.dst] = True
    b.read(pose, z.ts, z.uids, z.fix[:, None])
    return torch.cat([row[:, 0, :81] for row in b.reads.values()], -1), support


def aligned_data(m, z, geo, needs):
    obs = input_data(m, z, geo, False)
    del obs["route"]
    if needs:
        steps = geo["emp"][CTRL].sum(1)
        cols = []
        for v in steps:
            val, mask = query(z, z.pos + v)
            cols.append(torch.cat((val, mask[..., None].float()), -1).half())
        obs["field"] = torch.stack(cols, 1)
    return obs


def input_data(m, z, geo, access):
    current = query(z, z.pos)[0]
    obs = dict(
        b=z.b,
        record=m.denoiser.record_read(z.prior[:, 0]),
        g=z.g,
        p=z.p,
        v=z.v,
        fix=z.fix,
        prev=z.recent,
        current=current,
        route=z.p[:, geo["sensor"]] * geo["visible"][None, :, :, None],
    )
    if access:
        disp = geo["emp"][CTRL[:, :4]].cumsum(1)
        values = []
        flags = []
        for sub in (2, 3):
            vs = []
            oks = []
            for k in range(8):
                val, mask = query(z, z.pos + disp[k, sub])
                j = geo["address"][CTRL[k, 3]]
                vs.append(val[:, j])
                oks.append(mask[:, j])
            values.append(torch.stack(vs, 1))
            flags.append(torch.stack(oks, 1))
        obs.update(target=torch.stack(values, 2), match=torch.stack(flags, 2))
    return {k: v.half() if v.is_floating_point() else v for k, v in obs.items()}


def update(model, E, z, motor, obs, reward, dead, displacement, key):
    b = model.belief
    y, car = b(torch.cat([z.tok, b.action(motor[:, None])], 1), z.before)
    torch.testing.assert_close(y[:, 0], z.b, rtol=0.002, atol=0.002)
    pred = y[:, 1:2]
    incoming = motor[:, None]
    z.ts = z.ts + 1
    z.pos = z.pos + displacement[:, None]
    fix = torch.ones_like(z.pos)
    z.bank.read(z.pos, z.ts, z.uids, fix)
    memory = (b.memory(pred), z.record)
    p, v = model.perception.periphery(obs)
    noise = R.rng(key)
    pc, vc = M.context_noise((p, v), E.context / model.denoiser.k_max, noise)
    gaze = sample_fixation(
        E, pc, vc, incoming, memory, torch.rand((len(p), 1), generator=noise, dtype=torch.float64), z.pos
    )
    g = model.perception.sharp(M.crop(obs, gaze).flatten(0, 1))[:, None]
    z.cache = M.context_pass(
        model.denoiser,
        (p, g, v),
        incoming,
        memory,
        gaze,
        z.cache,
        model.cfg,
        R.rng(key + 1),
        place=z.bank,
        pos=z.pos,
    )
    z.prior, z.record = model.record.scan(p, torch.zeros_like(incoming, dtype=torch.bool), z.record[:, 0])
    emb = b.percept_embed(M.Percept(p, g, v, gaze), z.record)
    z.tok = b.tokens(emb, reward[:, None], dead[:, None], incoming)[:, 0:1]
    z.before = car
    z.b = b(z.tok, car)[0][:, 0]
    z.p = p[:, 0]
    z.v = v[:, 0]
    z.g = g[:, 0]
    z.fix = gaze[:, 0]
    z.recent = torch.cat([z.recent[:, 1:], incoming], 1)


@torch.no_grad()
def run(part, stride, check):
    assert read(OUT.parent / "selection.json")["winner"] == "address"
    model, cfg, ctl = C.make()
    d = C.Data()
    table = H.roots(d)
    E = C.eye(model, ctl, "published")
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    tick, render = simulator()
    geo = {k: torch.tensor(v) for k, v in data("geometry").items()}
    heads = {}
    from .aligned import Aligned

    aligned = "--aligned" in sys.argv
    stub = "replay" if aligned else "play"
    arms = ("sight", "store") if aligned else ("visible", "current", "address", "shift")
    for k in arms:
        if k == "shift":
            continue
        heads[k] = []
        for s in SEEDS:
            net = Aligned(k) if aligned else Planner(k)
            tag = "align" if aligned else "fit"
            net.load_state_dict(
                torch.load(OUT / f"{tag}_{k}_{s}.pt", weights_only=True, map_location="cpu")["state"]
            )
            heads[k].append(net.eval())
    for batch in range(part, 48, stride):
        name = f"{stub}{batch:03d}"
        if (OUT / (name + ".npz")).exists() and not check:
            continue
        tic = time.monotonic()
        root, initial, take, frame = start(model, d, table, batch)
        np.testing.assert_array_equal(render(initial), frame.numpy())
        result = dict(ep=table[take, 0], idx=take)
        length = 10 if check else 25
        keys = jax.random.split(jax.random.PRNGKey(1640200 + batch), length * 4).reshape(length, 4, 2)
        for arm in arms + (("repeat",) if check else ()):
            z = R.branch(root)
            sim = initial
            N = len(take)
            nets = heads[arm if arm in heads else ("store" if aligned else "address")]
            actions = []
            rewards = []
            deaths = []
            glances = []
            deltas = []
            plans = []
            for n in range(length):
                if n % 5 == 0:
                    inputs = (
                        aligned_data(model, z, geo, arm != "sight")
                        if aligned
                        else input_data(model, z, geo, arm not in ("visible", "current"))
                    )
                    pred = torch.stack(
                        [
                            net(inputs, torch.arange(N), "shift" if arm == "shift" else "full")[:, :, 0]
                            for net in nets
                        ]
                    )
                    choose = pred.mean(0).argmax(1)
                    commands = torch.tensor(CTRL[choose.numpy()])
                    plans.append(choose.numpy())
                cmd = commands[:, n % 5]
                sim, pix, r, dead, delta = tick(keys[n], sim, jnp.asarray(cmd.numpy(), jnp.int32))
                pix, r, dead, delta = [torch.tensor(np.array(x)) for x in (pix, r, dead, delta)]
                if n < length - 1:
                    update(model, E, z, cmd, pix[:, None], r, dead, delta, 7120300 + batch * 512 + 3 * n)
                actions.append(cmd.numpy())
                rewards.append(r.numpy())
                deaths.append(dead.numpy())
                deltas.append(delta.numpy())
                glances.append(z.fix.numpy())
            for k, arr in dict(
                action=actions, reward=rewards, death=deaths, plans=plans, delta=deltas, fix=glances[:-1]
            ).items():
                result[arm + "_" + k] = np.stack(arr, 1)
                if arm == "repeat":
                    np.testing.assert_array_equal(
                        result[arm + "_" + k], result[("store_" if aligned else "address_") + k]
                    )
        print(batch, round(time.monotonic() - tic, 1), flush=True)
        if check:
            return
        save(name, **result)


def stats():
    aligned = "--aligned" in sys.argv
    stub = "replay" if aligned else "play"
    z = C.combine([data(f"{stub}{i:03d}") for i in range(48)])
    e = z["ep"]
    assert len(e) == len(set(e)) == 192
    np.testing.assert_array_equal(
        e[z["idx"].argsort()],
        data("broad_games")["rows"][:, 0]
        if (OUT / "broad_games.npz").exists()
        else np.load(PAST / "broad_games.npz")["rows"][:, 0],
    )
    v = {}
    out = {}
    for method in ("store", "sight") if aligned else ("address", "visible", "current", "shift"):
        dead = z[method + "_death"]
        live = (dead.cumsum(1) - dead) == 0
        r = z[method + "_reward"] * live
        disc = r * 0.997 ** np.arange(25)
        v[method] = dict(
            total=disc.sum(1),
            reward=r.sum(1),
            first=disc[:, :5].sum(1),
            later=disc[:, 5:].sum(1),
            positive=(r > 0.49).sum(1),
            damage=np.minimum(r, 0).sum(1),
            death=dead.any(1),
            moves=(z[method + "_delta"].any(-1) & live).sum(1),
        )
    for k, m in v.items():
        out[k] = {
            metric: measure(e, a, y=v["sight" if aligned else "visible"][metric]) for metric, a in m.items()
        }
        out[k]["vs_address"] = measure(e, m["total"], y=v["store" if aligned else "address"]["total"])
        print(k, out[k]["total"])
    save(stub, **z)
    write(stub, out)


if __name__ == "__main__":
    if "--stats" in sys.argv:
        stats()
    else:
        run(
            *([int(x) for x in sys.argv[1].split("/")] if "/" in "".join(sys.argv[1:]) else [0, 1]),
            "--check" in sys.argv,
        )
