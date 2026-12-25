"""First 256 steps from reset. Held-out logged actions plus genuinely autonomous Classic, no FINAL episodes."""

from net import (
    DEV,
    torch,
    np,
    setup,
    save,
    guard,
    M,
    C,
    GR,
    RUN,
    ROOT,
    tensor,
    gen,
    cast,
    Motor,
    ckpt,
    time,
    F,
)
from agent import Actor, Execution, Selector, randomness, retire
from coach import start, current, merge, random_teacher, teach
from continue_world import labels, targets, D, T
from pathlib import Path
import sys, gc


def load(name, device):
    d = torch.load(RUN / name / "latest.pt", weights_only=False, map_location="cpu", mmap=True)
    m = M.M0(ckpt()["cfg"])
    m.load_state_dict(d["model"])
    m = m.eval().requires_grad_(False).to(device)
    bodies = {}
    for k, s in d["motor"].items():
        net = Motor(k)
        net.load_state_dict(s)
        bodies[k] = net.eval().requires_grad_(False).to(device)
    if d["custom"] is not None:
        eye = Selector(d["custom"]["name"], d, device)
        eye.load_state_dict(d["custom"]["head"])
    else:
        eye = Selector("published", d, device)
    return m, bodies, eye.eval().requires_grad_(False), d["step"]


def store(f, **data):
    temp = f.with_suffix(".part.npz")
    np.savez_compressed(temp, **data)
    temp.replace(f)


def cast_for(device):
    return torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16, cache_enabled=False)


def actions(seed, n, device):
    return randomness(n, seed, device)


def fresh(E):
    a = E.actor
    # Keep the CUDA graph and all model parameters. Reset every per-life input, bank and buffer.
    p = Execution(a, E.n, False)
    E.bank = p.bank
    E.state = p.state


def at(w, s):
    return torch.tensor(w, device=s.device)


def order(eps):
    return np.random.default_rng(17026).permutation(len(eps))[:320]


def worlds(m):
    eps = D.load_split(m.cfg)["dev"]
    return eps, labels("dev", eps)


@torch.no_grad()
def condition(a, snap, next_obs, truth, mask, seed, actual):
    frame, r, d, action, first, ep, pos, prev, rec, bp, hist, old, pv, eta, light, noise, u, gumbel, *rest = snap
    n = len(ep)
    w, probe, eps = random_teacher(n, 4, seed, a.device)
    z = start(a, snap)

    def sample(prob):
        return (prob.double().cumsum(1) < u[:, None]).sum(1).clamp_max(48)

    owned = actual
    replay = sample(z.prob)
    simple = (49 * u).long().clamp_max(48)
    order = truth[:, 0].argsort()
    perm = torch.empty_like(order)
    perm[order] = order.roll(len(order) // 2)
    if a.eye.b3:
        assert not (truth[perm, 0] == truth[:, 0]).any()
    other = a.eye.dist(a.eye(z.features, z.pre.reads, z.pre.c, z.intent[perm]), first, 1)
    center = a.eye.dist(a.eye(z.features, z.pre.reads, z.pre.c, z.intent, perm="mean"), first, 1)
    choices = torch.stack((owned, simple, sample(other), sample(center)), 1)
    target, _, branch = teach(a, snap, next_obs, choices, probe, eps, mode=True)
    other_v = branch if a.eye.factor else current(a, snap, z, choices, degraded=False)
    degraded = current(a, snap, z, choices[:, :1], degraded=True)
    out = dict(
        choices=choices,
        visual=target[:, :, 1],
        joint=target[:, :, 0],
        cmd=action,
        expert=mask,
        sensitivity=0.5 * (other - z.prob).abs().sum(1),
        twin=truth,
    )
    out["replay_flip"] = replay != owned
    if a.eye.factor:
        uniform = current(a, snap, z, w)
        crit = (
            uniform.policy["revise"][:, :, 0]
            .log_softmax(2)
            .gather(2, action[:, None, None].expand(-1, 4, 1))[:, :, 0]
        )
        priority = z.z[:, :, 2].gather(1, w)
        out.update(motor_proposal=priority, motor_value=crit)
    for k, y in other_v.policy.items():
        logits = torch.cat([y[:, :, 0], degraded.policy[k][:, :, 0]], 1)
        lp = logits.log_softmax(-1)
        out["motor_" + k] = lp.gather(2, action[:, None, None].expand(-1, 5, 1))[:, :, 0]
        out["top_" + k] = lp.argmax(-1)
        out["delta_" + k] = 0.5 * (lp[:, :1].exp() - lp[:, 1:].exp()).abs().sum(-1)
    return out


@torch.no_grad()
def histories(name, m, bodies, eye, eps, info, stamp, batch=16, limit=320, horizon=256, graph=True):
    dev = next(m.parameters()).device
    tag = "samples_" + name
    root = RUN / tag
    root.mkdir(exist_ok=True)
    ids = order(eps)[:limit]
    a = Actor(m, bodies, eye, dev, "logged", 1.0)
    a.track = True
    a.capture = True
    eng = Execution(a, batch, graph)
    names = list(bodies) + (["unrevised"] if "revise" in bodies else [])
    begin = time.monotonic()
    for lo in range(0, len(ids), batch):
        if dev.type == "cuda":
            guard()
        f = root / f"block{lo:04d}.npz"
        if f.exists():
            with np.load(f) as old:
                assert int(old["stamp"]) == stamp
            continue
        fresh(eng)
        games = ids[lo : lo + batch]
        ts = np.arange(horizon)
        steps = np.array([min(eps[i].T, horizon) for i in games])
        # Include the terminal observation for predicting the outcome of the last command.
        rec = [
            [(i, j + 1, t, 1, 1) if t <= eps[i].T else None for t in range(horizon + 1)]
            for j, i in enumerate(games)
        ]
        c = D.gather(eps, rec, sensor=m.cfg["memory"]["sensor"])
        lens = np.array([eps[i].T for i in games])
        c["source"] = np.repeat(games[:, None], horizon + 1, axis=1)
        c["length"] = np.repeat(lens[:, None], horizon + 1, axis=1)
        ok = c["valid"][:, :horizon]
        off, exo, act = info
        j = (off[games, None] + ts).clip(0, len(exo) - 1)
        good = ts[None] < steps[:, None]
        assert np.array_equal(c["action"][:, :horizon][good], act[j[good]])
        teach_mask = (~exo[j]) & good
        y = F.pad(torch.tensor(c["action"][:, :horizon], device=dev), (0, 7)).unfold(1, 8, 1)
        mask = F.pad(torch.tensor(teach_mask, device=dev), (0, 7)).unfold(1, 8, 1)
        cc = T.tensors(c, dev)
        nxt = cc["reward"][:, 1:]
        live = ~cc["terminated"][:, 1:]
        rng = np.random.default_rng(92413 + lo)
        trials = []
        for j in range(batch):
            avail = np.arange(8, steps[j])
            picks = {}
            for bit, bucket in enumerate(
                [
                    avail,
                    avail[(c["reward"][j, avail + 1] != 0) & ~c["terminated"][j, avail + 1]],
                    avail[c["terminated"][j, avail + 1]],
                ]
            ):
                if len(bucket):
                    q = int(rng.choice(bucket))
                    picks[q] = picks.get(q, 0) | (1 << bit)
            for t, tag0 in sorted(picks.items()):
                trials.append((j, t, tag0))
        trials = np.array(trials, int).reshape(-1, 3)
        actual = []
        arows = []
        brows = []
        edge = []
        collect = []
        conf = []
        with cast_for(dev):
            for t in range(horizon + 1):
                get = lambda k: cc[k][:, t].contiguous()
                asks = trials[trials[:, 1] == t]
                rows = torch.tensor(asks[:, 0], device=dev) if len(asks) else None
                take = trials[trials[:, 1] + 1 == t, 0]
                result = eng.advance(
                    *(
                        get(k)
                        for k in (
                            "frames",
                            "reward",
                            "terminated",
                            "action",
                            "first",
                            "episode",
                            "position",
                            "prev_action",
                            "ts",
                        )
                    ),
                    actions(613911 + lo * 1003 + t, batch, dev),
                    save_rows=rows,
                )
                cmd, ix, prob, z, bc, snapshot, pv = result
                if snapshot is not None:
                    arows.append(snapshot)
                    actual.append(ix[rows].clone())
                    edge.extend(asks)
                if len(take):
                    ii = torch.tensor(take, device=dev)
                    brows.append(
                        tuple(
                            v[ii].clone()
                            for v in (get("frames"), get("reward"), get("terminated"), get("position"), pv)
                        )
                    )
                if t == horizon:
                    break
                feat = m.outcome.features(eng.state[1], None)
                rr = m.outcome.reward_logp(feat, nxt[:, t]).float()
                co = F.logsigmoid(
                    torch.where(live[:, t], 1.0, -1.0) * m.outcome.cont_logit(feat, nxt[:, t]).float()
                )
                conf.append(torch.stack((rr, co, prob.max(-1).values, ix.float()), 1))
                if names:
                    collect.append(eng.observed_scores.clone())
            data = dict(
                rows=games,
                mask=mask,
                conf=torch.stack(conf, 1),
                legal=good,
                dead=~live,
                reward=nxt,
                label=y,
                names=np.array(names),
                stamp=stamp,
            )
            if names:
                z = torch.stack(collect, 1).log_softmax(-1)
                data.update(
                    nll=-z.gather(-1, y[:, :, None, :, None].expand(-1, -1, len(names), -1, 1)).squeeze(-1),
                    top=z[:, :, :, 0].argmax(-1),
                    score=z[:, :, :, 0].exp(),
                )
            if len(edge):
                edge = np.stack(edge)
                # Rotate only within the held-out batch and only as a diagnostic of the motor message.
                args, follow = merge(arows), merge(brows)
                indices = torch.tensor(edge, device=dev)
                site = condition(
                    a, args, follow, indices, mask[indices[:, 0], indices[:, 1], 0], 8722 + lo, torch.cat(actual)
                )
                data.update({"site_" + k: v for k, v in site.items()})
        cv = lambda x: x.cpu().numpy() if isinstance(x, torch.Tensor) else x
        for k, v in data.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                assert torch.isfinite(v).all(), k
        store(f, **{k: cv(v) for k, v in data.items()})
        if lo % (batch * 4) == 0:
            print(tag, lo, "elapsed", round(time.monotonic() - begin, 1), flush=True)
    print("finished", tag, limit, round(time.monotonic() - begin, 1), flush=True)


def sim():
    import jax

    env, params, reset, _, render = D.RP.env_and_render()

    def init(k):
        s = reset(k)[1]
        return s, render(s)

    def tick(k, s, a):
        _, u, r, d, _ = env.step(k, s, a, params)
        return u, render(u), r, d, u.player_position - s.player_position, u.achievements

    return jax.jit(jax.vmap(init)), jax.jit(jax.vmap(tick))


@torch.no_grad()
def interact(name, m, bodies, eye, eps, stamp, role, batch=32, limit=320, horizon=256, graph=True):
    import jax, jax.numpy as jnp

    device = next(m.parameters()).device
    init, tick = sim()
    agent = Actor(m, bodies, eye, device, role, 1.0)
    engine = Execution(agent, batch, graph)
    ids = order(eps)[:limit]
    dest = RUN / f"games_{name}_{role}"
    dest.mkdir(exist_ok=True)
    tic = time.monotonic()
    for lo in range(0, limit, batch):
        if device.type == "cuda":
            guard()
        f = dest / f"block{lo:04d}.npz"
        if f.exists():
            with np.load(f) as old:
                assert int(old["stamp"]) == stamp
            continue
        fresh(engine)
        indexes = ids[lo : lo + batch]
        keys = jnp.stack([D.RP._slot_keys(eps[i].shard, eps[i].slot)[0] for i in indexes])
        s, rgb = init(keys)
        for j, i in enumerate(indexes):
            np.testing.assert_allclose(rgb[j], D.frames_of(eps[i], 0, 0)[0], rtol=0, atol=1)
        randkeys = jax.random.split(jax.random.PRNGKey(77313 + lo), horizon * batch).reshape(horizon, batch, 2)
        reward = torch.zeros(batch, device=device)
        dead = reward.bool()
        pos = torch.zeros(batch, 2, device=device, dtype=torch.long)
        prev = torch.full((batch,), -1, device=device, dtype=torch.long)
        uid = torch.arange(batch, device=device)
        arr = []
        for t in range(horizon):
            with cast_for(device):
                values = engine.advance(
                    torch.as_tensor(np.array(rgb), device=device),
                    reward,
                    dead,
                    prev.clamp_min(0),
                    torch.full_like(dead, t == 0),
                    uid,
                    pos,
                    prev,
                    torch.full_like(prev, t),
                    actions(101093 + lo * 1024 + t, batch, device),
                )
            a, where, pr = values[:3]
            ix = a.cpu().numpy()
            s, rgb, r, d, move, ach = tick(randkeys[t], s, jnp.asarray(ix, jnp.int32))
            reward = torch.tensor(np.array(r), device=device, dtype=torch.float32)
            dead = torch.tensor(np.array(d), device=device, dtype=torch.bool)
            pos = pos + torch.tensor(np.array(move), device=device)
            prev = a.clone()
            arr.append((ix, where.cpu().numpy(), np.array(r), np.array(d), np.array(ach), np.array(move)))
        out = {
            k: np.stack(v, 1) for k, v in zip(("action", "choice", "reward", "done", "ach", "move"), zip(*arr))
        }
        assert np.isfinite(out["reward"]).all()
        store(f, **out, stamp=stamp, rows=indexes)
        print("played", name, role, lo, round(time.monotonic() - tic, 1), flush=True)
    print("finished", name, role, round(time.monotonic() - tic, 1), flush=True)


def main(args):
    cpu = "--cpu" in args
    smoke = "--smoke" in args
    if cpu:
        torch.set_num_threads(2)
        from importlib import import_module

        M.FunctionalMamba3.forward = import_module(
            "artifacts.experiments.20261119_increment_localization.localize"
        ).mamba3_cpu
        device = torch.device("cpu")
    else:
        setup()
        device = DEV
    for name in [v for v in args if not v.startswith("--")]:
        m, body, eye, stamp = load(name, device)
        eps, info = worlds(m)
        if not smoke and name == "motors":
            assert stamp == 625
        batch = 4 if smoke else 16
        cap = batch if smoke else 320
        horizon = 19 if smoke else 256
        key = ("streamcheck_" + device.type + str(stamp) + "_" if smoke else "") + name
        if "--games-only" not in args:
            histories(key, m, body, eye, eps, info, stamp, batch, cap, horizon, not cpu)
        if "--replay-only" not in args and body:
            for role in ["post", "prior", "revise"] if name == "motors" and not smoke else ["revise"]:
                interact(key, m, body, eye, eps, stamp, role, batch if smoke else 32, cap, horizon, not cpu)
                gc.collect()
                if not cpu:
                    torch.cuda.empty_cache()
        del m, body, eye
        gc.collect()
        if not cpu:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
