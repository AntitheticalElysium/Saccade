"""End-to-end continuation. No intervention modifies canonical Saccade or its callers."""

from store import *
from dataclasses import fields
import time, os, random, gc
from types import MethodType

ARMS = ["joint", "space", "belief", "soft", "scaffold"]


def setup(seed=53782):
    guard()
    torch.cuda.set_per_process_memory_fraction(0.76)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)


def load(arm, streams=4, resume=None, training=True):
    assert arm in ARMS or arm == "steady"
    ck = torch.load(encode.CK, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    cfg["data"]["streams"] = streams
    assert not cfg["heads"].get("movement")
    m = M.M0(cfg).to(dev)
    m.load_state_dict(ck["model"])
    prev = torch.load(
        ROOT.parent / "20261220_law_demand/run/control_1800.pt",
        weights_only=False,
        map_location="cpu",
        mmap=True,
    )
    st = m.state_dict()
    assert prev["arm"] == "control" and prev["k"] == 1799
    st.update(prev["model"])
    m.load_state_dict(st)
    m.harmoniser.load_state_dict(prev["harmoniser"])
    assert m.record is not None and P == cfg["data"]["context_prefix"]
    assert np.array_equal(m.denoiser.place.location.world.nonzero().flatten().cpu().numpy(), S)
    opt = None
    if training:
        o = cfg["optimizer"]
        opt = torch.optim.AdamW(m.param_groups(), lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"])
        opt.load_state_dict(prev["opt"])
    for name, p in m.named_parameters():
        p.requires_grad_(name.startswith(("denoiser.", "belief.", "tsp.", "pixels.", "outcome.")))
    m.denoiser.checkpoint = True
    # Both percept and record inputs are detached already. There is no encoder gradient to route twice.
    cfg["losses"]["route_by_role"] = False
    m.arm = arm
    torch.manual_seed(1812)
    m.visual = Vision(4 if arm == "soft" else 2).to(dev)
    old = torch.load(
        ROOT.parent / "20261218_request_context/run/final1812.pt", map_location="cpu", weights_only=True
    )
    m.visual.load_state_dict(old["softmax_no_belief" if arm == "soft" else "no_belief"])
    torch.manual_seed(53782)
    m.assoc = Association(arm == "scaffold").to(dev)
    key = "none" if arm == "space" else "latent"
    init = torch.load(
        ROOT.parent / f"20261221_shared_memory/run/percept+{key}+balanced_53782.pt",
        map_location="cpu",
        weights_only=True,
    )
    check = m.assoc.load_state_dict(init, strict=False)
    assert set(check.missing_keys) == (
        {"age"}
        | ({"extra.weight"} if arm == "scaffold" else set())
        | ({f"value.{i}.{k}" for i in (0, 1) for k in ("weight", "bias")} if arm == "space" else set())
    )
    assert not check.unexpected_keys
    if training:
        for module in [m.visual, m.assoc]:
            opt.add_param_group(
                dict(params=list(module.parameters()), weight_decay=0.002, lr_scale=1.0, new=True)
            )
    if resume is not None:
        m.load_state_dict(resume["m"])
        if training:
            opt.load_state_dict(resume["opt"])
    m.train(training)
    m.belief.forward = MethodType(run_belief, m.belief)
    m.perception.forward = MethodType(cached, m.perception)
    m.denoiser.place.run = lambda *args: m.active.reads
    return m, opt


def cached(self, frames, fix):
    a = self.tokens
    s = slice(P, None) if frames.shape[1] == a.p.size(1) - P else slice(0, P)
    return M.Percept(a.p[:, s], a.g[:, s], a.v[:, s], a.fix[:, s])


def run_belief(b, x, carry, seq_idx=None, backend=None):
    rt = b.active
    out = []
    for i, (norm, mix, c) in enumerate(zip(b.norms, b.mixers, carry)):
        if i == 3:
            p, a = x[:, ::2].float(), x[:, 1::2].float()
            with torch.autocast("cuda", enabled=False):
                h = rt.model.assoc
                k, v = h.write(p, a)
                r = rt.columns
                r.update(key=k, value=v, percept=p, after_command=a)
                rt.db.append(r)
                msg = h(p, rt.db, rt.mode)
                x = torch.stack([p + msg, a], 2).flatten(1, 2).to(x.dtype)
                rt.msg = msg.detach()
        y, c = mix(norm(x), c, seq_idx, backend)
        x = x + y
        out.append(c)
    final = b.final_norm(x)
    rt.post = final.detach()
    return final, tuple(out)


def columns(m, c, per, start, prefix):
    take = lambda k: c[k][:, prefix:]
    pos = take("position")
    return dict(
        life=take("episode"),
        first=take("first"),
        action=take("action"),
        terminal=take("terminated"),
        pos=pos,
        motion=take("motion"),
        phase=m.denoiser.place.location.phase(pos),
        fix=take("fixation"),
        time=torch.arange(start, start + pos.size(1), device=dev)[None].expand(pos.size(0), -1),
        p=per.p[:, prefix:].half(),
        g=per.g[:, prefix:].half(),
        v=per.v[:, prefix:].half(),
    )


def connect(m, c, per, db, prefix=0, mode="on"):
    f = columns(m, c, per, db.t, prefix)
    if m.arm == "scaffold":
        f["cat"] = m.outcome.bin_of(c["reward"][:, prefix:])
    ctx = NS(columns=f, db=db, model=m, mode="deny" if m.arm == "space" else mode)
    m.belief.active = m.active = ctx
    return ctx


# Writer uses the contemporaneous model driven only by sensed tokens. No place injection, incoming
# belief, future frame or privileged label in the sensory basis. Train phi_v with the read, as in AP1.
def observe(m, per, offset, ids):
    den = m.denoiser
    b, t = per.p.shape[:2]
    enable = torch.is_grad_enabled()

    def write(z):
        return lambda i, h: capture(z, i, h)

    def capture(z, i, h):
        if i % 2 == 0:
            with torch.set_grad_enabled(enable):
                v = den.place.value(i // 2, h[:, :, : M.NT].detach(), fix)
                z.append(v.reshape(len(fix), 82, 16)[:, m.visual.slots].half())
        return h

    frames = [a.flatten(0, 1) for a in per.parts()]
    boxes = per.fix.flatten(0, 1)
    blocks = []
    # Separate deterministic generator from the training noise.
    with torch.no_grad(), T.autocast(dev, m.cfg):
        noises = []
        for j, world in enumerate(ids):
            # Keyed in fixed subblocks to keep evidence identical under chunking and resume.
            st = []
            for g in range(offset // 64, (offset + t + 63) // 64):
                rng = torch.Generator(device=dev).manual_seed(71000 + int(world) * 1000 + g)
                st.append([torch.randn(64, *a.shape[1:], device=dev, generator=rng) for a in frames])
            noises.append([torch.cat(u)[offset % 64 : offset % 64 + t] for u in zip(*st)])
        noisy = [(0.875 * a + 0.125 * torch.cat(n)) for a, n in zip(frames, zip(*noises))]
    for i in range(0, b * t, 128):
        sl = slice(i, i + 128)
        fix = boxes[sl, None]
        code = torch.full((len(fix), 1), M.shortcut_code(7, 3, 8), device=dev, dtype=torch.long)
        z = []
        with torch.no_grad(), T.autocast(dev, m.cfg):
            den.step(
                tuple(u[sl, None] for u in noisy),
                code,
                torch.full_like(code, -1),
                m.belief.memory(torch.zeros(len(fix), 1, 256, device=dev)),
                fix,
                den.new_cache(),
                place=write(z),
                pos=torch.zeros_like(fix),
            )
        blocks.append(torch.stack(z, 2))
    return torch.cat(blocks).view(b, t, N, 4, 16)


def spatial(m, per, c, ctx, lanes, prefix, how="on"):
    # Reserve the same timestamps for both consumers. The single append occurs in run_belief.
    t = ctx.db.t
    fresh = M.Percept(*(a[:, prefix:] for a in per.parts()), per.fix[:, prefix:])
    with T.autocast(dev, m.cfg):
        ctx.columns["visual_key"] = m.visual.key_at(
            fresh, {k: c[k][:, prefix:] for k in ("motion", "prev_action")}
        ).half()
    ctx.columns["sensory"] = observe(m, fresh, t, ctx.db.ids)
    return np.broadcast_to(np.arange(t - prefix, t + fresh.p.shape[1]), (len(lanes), per.p.shape[1]))


def forward(m, lanes, st, L, boot, iteration, sp="on", mv="on", evalonly=False):
    c, per = batch(lanes, st.db.t, L)
    m.perception.tokens = per
    ctx = connect(m, c, per, st.db, P, mv)
    ts = spatial(m, per, c, ctx, lanes, P)
    flag = "deny" if m.arm == "belief" else sp

    def attach(*unused):
        assert st.db.t == ts[0, -1] + 1
        ctx.reads = SpatialRun(m, st.db, lanes, ts, per.fix, flag)
        return ctx.reads

    m.denoiser.place.run = attach
    res = T.p1_losses(m, c, st.carry, st.cache, None, m.cfg, boot, iteration, None, st.record, None, {})
    terms, carry, buf, record = res[:4]
    st.cache = buf.detach().clone()
    st.record = record.detach().clone()
    st.carry = tuple(M.Mamba3Carry(*(getattr(z, f.name).detach().clone() for f in fields(z))) for z in carry)
    return terms


def newstate(m, ids):
    n = len(ids)
    return NS(
        db=History(ids),
        record=m.record.zero(n, dev),
        carry=m.belief.initial(n, dev),
        cache=torch.zeros(n, P + 1, 256, device=dev),
    )


def release(m, st):
    st.db.seal()
    m.perception.tokens = m.active = m.belief.active = None
    m.denoiser.place.run = None


def save(path, m, opt, states, k):
    info = [
        dict(ids=st.db.ids, rows=st.db.rows, t=st.db.t, carry=st.carry, cache=st.cache, record=st.record)
        for st in states
    ]
    tmp = path.with_suffix(".tmp")
    torch.save(
        dict(
            m=m.state_dict(),
            arm=m.arm,
            opt=opt.state_dict(),
            states=info,
            k=k,
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(),
            np=np.random.get_state(),
            py=random.getstate(),
        ),
        tmp,
    )
    tmp.replace(path)


def restore(path, streams):
    raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m, opt = load(raw["arm"], streams, raw)
    states = []
    for item in raw["states"]:
        st = newstate(m, item["ids"])
        st.db.rows = {k: v.to(dev) for k, v in item["rows"].items()}
        st.db.t = item["t"]
        st.cache = item["cache"].to(dev)
        st.record = item["record"].to(dev)
        st.carry = tuple(
            M.Mamba3Carry(*(getattr(z, f.name).to(dev) for f in fields(z))) for z in item["carry"]
        )
        states.append(st)
    torch.set_rng_state(raw["cpu"])
    torch.cuda.set_rng_state(raw["cuda"])
    np.random.set_state(raw["np"])
    random.setstate(raw["py"])
    return m, opt, states, raw["k"]


def update(m, opt, states, groups, L, k, ngrad=False):
    torch.manual_seed(991203 + k)
    boot = T.bootstrap_rows(m.cfg, 1, 17425 + k)
    opt.zero_grad(set_to_none=True)
    terms = []
    n = 0
    for st, lanes in zip(states, groups):
        b = len(lanes)
        assert st.db.ids == tuple(x.g * 24 + x.j for x in lanes)
        tr = forward(m, lanes, st, L, boot[n : n + b], 17425 + k)
        loss = m.harmoniser(T.groups(tr)) + tr["noise"]
        (loss * b / len(boot)).backward()
        terms.append({q: v.detach() for q, v in tr.items()})
        n += b
        release(m, st)
    assert n == len(boot)
    grads = {}
    if ngrad:
        for layer in [
            "belief.mixers.0",
            "belief.mixers.4",
            "denoiser.blocks.2",
            "denoiser.place.stores.0.phi_v",
            "visual.key",
            "visual.query",
            "visual.clock",
            "visual.output",
            "assoc.query",
            "assoc.key",
            "assoc.value",
            "assoc.age",
            "assoc.read",
            "assoc.extra",
        ]:
            norms = [
                v.grad.float().norm()
                for name, v in m.named_parameters()
                if name.startswith(layer) and v.grad is not None
            ]
            if norms:
                grads[layer] = float(torch.stack(norms).norm())
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    avg = {key: float(torch.stack([tt[key] for tt in terms]).mean()) for key in terms[0]}
    return dict(grad=float(grad), losses=avg, branches=grads)
