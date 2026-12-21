"""Full resident AP1 training benchmark (not a canonical trainer).
Acquisition and world use disjoint table copies. Only the scored learner commits.
"""

from live import *
import table as memory
from saccade import predictive_eye as PE
import yaml, tempfile
import inspect


def timer():
    torch.cuda.synchronize()
    return time.monotonic()


def make(dst, b, config):
    m, opt = load("joint", b)
    ck = torch.load(RUN / "joint/final.pt", map_location="cpu", mmap=True, weights_only=False)
    m.load_state_dict(ck["m"])
    opt.load_state_dict(ck["opt"])
    cfg = m.cfg
    cfg["losses"]["route_by_role"] = True
    cfg["data"]["streams"] = b
    m.perception.__dict__.pop("forward", None)
    m.perception.requires_grad_(True)
    recipe = yaml.safe_load(Path("saccade/m0.yaml").read_text())
    mv = recipe["heads"]["movement"]
    cfg["heads"]["movement"] = mv
    torch.manual_seed(mv["init_seed"])
    m.movement = M.Movement(cfg, len(m.denoiser.phys) + M.G).to(dev)
    opt.add_param_group(dict(params=list(m.movement.parameters()), lr=1e-5))
    # Plug in published eye, including anchor and fit state (real replay).
    e = PE.Controller(m, cfg, dst, dev, 1)
    original = torch.load(encode.CK, map_location="cpu", mmap=True, weights_only=False)["fixation_controller"]
    e.load_state(dict(original, trace_rows=0, log_bytes=0))
    ctx = NS(model=m, opt=opt, ctrl=e, live=memory.blank(b, dev), snapshots={}, config=config)
    if hasattr(e.rollout, "weights"):
        wrapped = e.rollout.model.belief
        wrapped.forward = MethodType(memory.belief, wrapped)
        wrapped.ctl = ctx
        wrapped.mode = "roll"
    memory.attach_eye(ctx)
    m.belief.forward = MethodType(memory.belief, m.belief)
    m.belief.ctl = ctx
    m.belief.mode = "roll"

    # Retain the output at the exact call where perception saw all current observations.
    def save_sensor(mod, inp, out):
        if out.p.size(1) > P:
            ctx.actual = out

    m.perception.register_forward_hook(save_sensor)
    for g in opt.param_groups:
        g["lr"] = 0.00012 if g.get("new") else 0.00001 * g.get("lr_scale", 1.0)
    return ctx


def make_chunk(xs, t, L, fix):
    r = np.arange(t - P, t + L)
    xj = r.clip(0)

    def collect(fn, fill=0):
        v = np.stack([fn(x)[xj] for x in xs])
        v[:, r < 0] = fill
        return v

    first = collect(lambda x: x.z["first"])
    return dict(
        action=collect(lambda x: x.z["act"]).astype("i8"),
        prev_action=collect(lambda x: x.prev, -1).astype("i8"),
        reward=collect(lambda x: x.z["reward"]),
        terminated=collect(lambda x: x.z["done"]),
        first=first,
        episode=collect(lambda x: x.z["life"]).astype("i8"),
        valid=collect(lambda x: x.z["valid"]),
        ts=collect(lambda x: np.arange(x.n) - x.ix.first),
        position=collect(lambda x: x.z["position"]).astype("i8"),
        motion=collect(lambda x: x.z["delta"]).astype("i8"),
        fixation=fix[:, xj].copy(),
        frames=collect(lambda x: x.rgb),
    )


def catcarry(states):
    return tuple(
        M.Mamba3Carry(*(torch.cat([getattr(u, f.name) for u in group]) for f in fields(group[0])))
        for group in zip(*[v.carry for v in states])
    )


def prepare(ctx, ids, micro, limit):
    lanes = []
    for w in ids:
        g, j = divmod(w, 24)
        x = fixed_lane(g, j, n=limit)
        assert x.n == limit
        x.rgb = np.load(D / f"rgb{g}.npy", mmap_mode="r")[j, :limit]
        lanes.append(x)
    ctx.xs = lanes
    ctx.hist = NS(hist=[[] for _ in ids])
    ctx.fix = np.random.default_rng(1998).integers(1, 8, size=(len(ids), limit, 2))
    ctx.parts = []
    for pick in np.array_split(np.arange(len(ids)), micro):
        who = tuple(ids[j] for j in pick)
        st = newstate(ctx.model, who)
        st.totals = memory.blank(len(who), dev)
        st.rows = pick
        st.db.cap = limit
        ctx.parts.append(st)
    return ctx


def reset_live(ctx):
    for j, b in enumerate(ctx.live):
        b.copy_(torch.cat([st.totals[j] for st in ctx.parts]))
    ctx.snapshots.clear()


def train(ctx, L, idx, kind="ramp", early=False, verify=False):
    stime = timer()
    states = ctx.parts
    b = len(ctx.xs)
    m = ctx.model
    t = states[0].db.t
    c = make_chunk(ctx.xs, t, L, ctx.fix)
    reset_live(ctx)
    m.belief.mode = "roll"
    step = idx + (800 if early else 11480)
    ctx.ctrl.prepare(
        c,
        ctx.hist,
        catcarry(states),
        torch.cat([v.cache for v in states]),
        torch.cat([v.record for v in states]),
        (idx + 4) * b * L + 4194304,
        step,
    )
    ctx.fix[:, t : t + L] = c["fixation"][:, P:]
    eye_end = timer()
    boot = T.bootstrap_rows(m.cfg, 1, step)
    ctx.opt.zero_grad(set_to_none=True)
    m.belief.mode = "learn"
    metrics = []
    for st in states:
        xs = [ctx.xs[i] for i in st.rows]
        r = st.rows
        sub = {k: v[r] for k, v in c.items()}
        subgpu = {k: torch.as_tensor(v, device=dev) for k, v in sub.items() if k != "frames"}
        part = NS(old=st.totals, db=st.db, appended=False, c=subgpu)
        ctx.part = part

        # Build columns at the first belief token. Both belief loss routes see the same prior.
        def on_in(mod, args):
            if part.appended:
                return
            real = ctx.actual
            take = lambda k: subgpu[k][:, P:]
            pos = take("position")
            prefixless = {k: v[:, P:] for k, v in subgpu.items()}
            part.fields = columns(m, prefixless, real, t, 0)
            if kind == "reference":
                with T.autocast(dev, m.cfg):
                    part.fields["visual_key"] = m.visual.key_at(real, prefixless).half()
                part.fields["sensory"] = observe(m, real, t, st.db.ids)
            elif kind != "empty":
                add_sensory(m, part.fields, real, subgpu, P, kind)

        hook = m.belief.register_forward_pre_hook(on_in)
        ti = np.broadcast_to(np.arange(t - P, t + L), (len(r), L + P))

        def attach(*args):
            part.run = initialize(m, part.db, xs, ti, subgpu["fixation"], kind) if kind != "empty" else None
            return part.run

        m.denoiser.place.run = attach
        out = T.p1_losses(
            m,
            sub,
            st.carry,
            st.cache,
            None,
            m.cfg,
            boot[r],
            step,
            None,
            st.record,
            None,
            {} if kind != "empty" else None,
            gaze_credit=ctx.ctrl.capture(r),
        )
        hook.remove()
        terms, carry, buf, record = out[:4]
        assert part.appended and part.db.t == t + L
        loss = m.harmoniser(T.groups(terms)) + terms["noise"] + terms["movement"]
        (loss / len(states)).backward()
        if kind in ["ramp", "scored"]:
            assert part.run.fired == [0, 1, 2, 3]
        st.cache = buf.detach().clone()
        st.record = record.detach().clone()
        st.carry = tuple(
            M.Mamba3Carry(*(getattr(v, f.name).detach().clone() for f in fields(v))) for v in carry
        )
        st.totals = part.new
        st.db.seal()
        metrics.append(
            torch.stack([terms[k].detach() for k in ["g1", "reward_forecast_1", "cont_forecast", "movement"]])
        )
        del out, terms, carry, loss
        m.denoiser.place.run = None
        ctx.part = ctx.actual = None
        del part
    if verify:
        for module in [m.perception, m.belief, m.assoc, m.movement, m.denoiser] + (
            [m.visual] if kind != "empty" else []
        ):
            assert any(p.grad is not None and bool(p.grad.norm() > 0) for p in module.parameters())
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
    train_end = timer()
    m.belief.mode = "credit"
    if ctx.snapshots:
        ctx.hypothesis = torch.stack([ctx.snapshots[k] for k in sorted(ctx.snapshots)])
    ctx.ctrl.learn(b * L)
    last = timer()
    ctx.opt.step()
    end = timer()
    if verify:
        print("checks", ctx.ctrl.served_version, ctx.ctrl.mixture.item(), ctx.ctrl.labelled, flush=True)
    import hashlib

    return dict(
        fix_hash=hashlib.sha256(c["fixation"][:, P:].copy().tobytes()).hexdigest(),
        total=end - stime,
        gaze=eye_end - stime,
        world=train_end - eye_end,
        teach=last - train_end,
        optimizer=end - last,
        step=t,
        labels=len(ctx.snapshots),
        peak=torch.cuda.max_memory_allocated() / 2**30,
        grad=grad.item(),
        quality=torch.stack(metrics).mean(0).tolist(),
    )


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--mode", default="ramp")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--l", type=int, default=64)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--micro", type=int, default=0)
    ap.add_argument("--flags", default="")
    ap.add_argument("--early", action="store_true")
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--seed", type=int, default=48404)
    ap.add_argument("--examine", action="store_true")
    a = ap.parse_args()
    start()
    if a.flags:
        import optimize

        optimize.install(a.flags)
    b = a.b
    with tempfile.TemporaryDirectory(dir=cache) as d:
        ctx = make(Path(d), b, a)
        if a.shadow:
            ctx.ctrl.served_version = 0
            ctx.ctrl.mixture.zero_()
        micro = a.micro or (2 if a.l == 64 else 8)
        ids = list(np.random.default_rng(a.seed).permutation(np.arange(28 * 24, 37 * 24))[:b])
        prepare(ctx, ids, micro, a.n * a.l)
        history = []
        for i in range(a.n):
            guard()
            row = train(ctx, a.l, i, a.mode, a.early, i == 0)
            if a.examine:
                if not i:
                    # The optimizer leaves the clipped gradients in place.
                    grads = {
                        key: p.grad.detach().cpu()
                        for key, p in ctx.model.named_parameters()
                        if p.grad is not None
                    }
                    torch.save(grads, cache / f"{a.name}_grads.pt")
                if not a.shadow:
                    table = torch.cat([s.totals[0] for s in ctx.parts])
                    delta = table - ctx.live[0]
                    row["roll_table_rel"] = float(delta.norm() / table.norm().clamp_min(1.0e-9))
                torch.save(
                    dict(
                        fix=torch.tensor(ctx.fix[:, : a.l * (i + 1)]),
                        steps=ctx.ctrl.updates,
                        labels=ctx.ctrl.labelled,
                    ),
                    cache / f"{a.name}_trace.pt",
                )
            history.append(row)
            save(a.name, dict(params=vars(a), ids=ids, history=history))
            print(i, row, flush=True)


if __name__ == "__main__":
    main()
