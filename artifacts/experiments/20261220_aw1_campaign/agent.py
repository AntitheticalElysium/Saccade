"""Live split-sense AP1, gaze and motor policies. The world is blind to the two agents' private states."""

from net import nn, torch, np, F, M, C, GR, DEV, make_eye, RUN, cast, gen
from context import Split, place_table, update, retire, pieces
from dataclasses import fields
from types import SimpleNamespace as NS
import math


def unpack(carry):
    return tuple(getattr(o, f.name) for o in carry for f in fields(o))


def pack(a):
    return tuple(M.Mamba3Carry(*a[k : k + 4]) for k in range(0, len(a), 4))


def static_input(a):
    return tuple(q.detach().clone().contiguous() for q in a)


def choose(prob, u):
    return (prob.double().cumsum(1) < u[:, None]).sum(1).clamp_max(48)


def make_body(name):
    from net import Motor

    return Motor(name)


class Selector(nn.Module):
    def __init__(self, tag, ck, device, load=True):
        super().__init__()
        self.tag = tag
        self.base = tag in ["published", "00", "01", "10", "11"]
        self.b3 = tag in ["10", "11"]
        self.c2 = tag in ["01", "11"]
        self.factor = tag in ["00", "01", "10", "11"]
        self.raw = make_eye("endpoint" if self.base else tag)
        if self.base:
            state = ck["fixation_controller"]
            self.raw.load_state_dict(state["published"])
        else:
            state = torch.load(RUN / f"spread_{tag}9219.pt", map_location="cpu", weights_only=True)
            self.raw.load_state_dict(state["head"])
        for k in ["mean", "std", "scale"]:
            self.register_buffer(k, state[k].detach().float().cpu().clone())
        if self.factor:
            # Match number of parameters. B3 off always sees the same direction.
            self.register_buffer("fixed", F.normalize(torch.randn(256), dim=0) * 16)
            self.plan = nn.Linear(256, 64, bias=False)
            self.keys = nn.Sequential(nn.Linear(512, 96), nn.GELU(), nn.Linear(96, 3 * 64))
            self.action = nn.Sequential(nn.Linear(512, 96), nn.GELU(), nn.Linear(96, 1))
            nn.init.zeros_(self.keys[-1].weight)
            nn.init.zeros_(self.keys[-1].bias)
            nn.init.zeros_(self.action[-1].weight)
            nn.init.zeros_(self.action[-1].bias)
            self.register_buffer("norm_motor", torch.tensor(1.0))
        self.register_buffer("share", torch.tensor(1.0))
        self.to(device)

    def forward(self, features, views, cond, intent, perm=None):
        with torch.autocast(features.device.type, enabled=False):
            x = (features.detach().half().float() - self.mean) / self.std
        if not self.base:
            return self.raw(x, views, cond)
        with torch.autocast(features.device.type, enabled=False):
            score = self.raw(x)
            if not self.factor:
                return score
            p = intent.detach().float() if self.b3 else self.fixed[None].expand(len(x), -1)
            if perm == "mean":
                p = self.fixed[None].expand(len(x), -1)
            elif perm == "wrong":
                p = p.roll(1, 0)
            q = self.plan(p)
            v = self.keys(x).unflatten(-1, (3, 64))
            return torch.cat([score, self.action(x)], 2) + (q[:, None, None] * v).sum(3) / 8

    def dist(self, logits, first, mixture=0.8, motor_weight=0.25):
        x = logits[:, :, :2].sum(-1)
        if self.c2:
            alpha = self.share * motor_weight
            x = (x + 2 * alpha * logits[:, :, 2]) / (1 + alpha)
        prob = (x / 0.125).softmax(-1)
        return torch.where(first[:, None], torch.full_like(prob, 1 / 49), prob * mixture + (1 - mixture) / 49)


class Actor:
    """The same code processes logged frames, conditional counterfactuals and real interactive observations."""

    def __init__(self, m, bodies, eye, device, role="logged", share=0.8):
        self.m = m
        self.eye = eye
        self.bodies = bodies
        self.s = Split(m, device)
        self.device = device
        self.role, self.share = role, share
        self.track = False
        self.capture = False
        self.rotary = (self.s.spatial.cos()[None, None, None], self.s.spatial.sin()[None, None, None])
        self.context = M.shortcut_code(7, 3, 8)
        self.nkeys = 2 * len([q for q in m.denoiser.blocks if q.temporal])

    def look_inputs(self, p, v, r, bp, pos, prev, code, pre):
        if not self.eye.base:
            return pre.feat
        den = self.s.d
        base = GR.physical_base(den, p[:, None], v[:, None], r[:, None], code[:, None], prev[:, None])
        angle = den.time_angles(pos.new_zeros((), dtype=torch.float), pos[:, None]).unsqueeze(2)
        now = GR.current_tokens(
            den, base, self.m.belief.memory(bp[:, None]), self.rotary, (angle.cos(), angle.sin())
        )
        return GR.take_windows(now, self.s.w)

    def intention(self, pre, bp):
        if "revise" in self.bodies:
            return self.bodies["revise"].before(pre.reads, pre.c, bp)
        return self.bodies["prior"].before(pre.reads, pre.c, bp) if "prior" in self.bodies else bp

    def decision(self, kind, pre, post, bp, bc, intent):
        net = self.bodies[kind]
        p = net.before(pre.reads, pre.c, bp) if kind == "prior" and "revise" in self.bodies else intent
        return net.logits(net.after(post.reads, post.c, bc, p))

    def start(self, frame, first, ep, pos, prev, rec, bp, hist, old, place, eta, light):
        b = self.m.belief
        prior = bp * (~first[:, None])
        p, v = self.m.perception.periphery(frame)
        r, rst = self.m.record.scan(p[:, None], first[:, None], rec)
        pc, vc = 0.875 * p + 0.125 * eta, 0.875 * v + 0.125 * light
        code = torch.full_like(prev, self.context)
        past = self.s.prefix(hist, old, ep)
        pre = self.s.before(pc, vc, r[:, 0], prior, pos, prev, place, past, code)
        features = self.look_inputs(pc, vc, r[:, 0], prior, pos, prev, code, pre)
        intent = self.intention(pre, prior)
        z = self.eye(features, pre.reads, pre.c, intent)
        probs = self.eye.dist(z, first, self.share)
        return NS(
            p=p,
            v=v,
            prior=prior,
            r=r[:, 0],
            rst=rst[:, 0],
            pre=pre,
            past=past,
            code=code,
            features=features,
            intent=intent,
            z=z,
            prob=probs,
        )

    def step(self, args):
        (
            frame,
            reward,
            term,
            act,
            first,
            ep,
            pos,
            prev,
            rec,
            bp,
            hist,
            old,
            place,
            eta,
            light,
            noise,
            u,
            gumbel,
            *cs,
        ) = args
        b = self.m.belief
        z = self.start(frame, first, ep, pos, prev, rec, bp, hist, old, place, eta, light)
        ix = choose(z.prob, u)
        fix = self.s.centres[ix]
        g = self.m.perception.sharp(M.crop(frame, fix))
        post = self.s.after(z.pre, 0.875 * g + 0.125 * noise, fix, pos, prev, place, z.past, z.code)
        carry = GR.reset_carry(pack(cs), first)
        obs = M.Percept(z.p, g, z.v, fix)
        command = act
        if self.role != "logged":
            em = b.percept_embed(obs, z.rst)
            tok = b.tokens(em[:, None], reward[:, None], term[:, None], prev[:, None].clamp_min(0))[:, :1]
            corrected = b(tok, carry, backend="contiguous")[0][:, 0]
            score = self.decision(self.role, z.pre, post, z.prior, corrected, z.intent)
            command = (score[:, 0] + gumbel).argmax(1)
        bc, nxt, state = pieces(b, obs, z.rst, reward, term, command, carry)
        log = []
        if self.track:
            for name in self.bodies:
                log.append(self.decision(name, z.pre, post, z.prior, bc, z.intent))
            if "revise" in self.bodies:
                log.append(self.bodies["revise"].logits(z.intent))
            if log:
                log = [torch.stack(log, 1)]
        extra = ()
        if self.capture:
            extra = (z.p, z.v, z.rst, z.pre.c, z.features, z.intent, *[u for pair in z.pre.raw for u in pair])
        return (
            command,
            ix,
            z.prob,
            z.z,
            bc,
            z.rst,
            nxt,
            self.s.next(hist, post.new),
            torch.cat([old[:, 1:], ep[:, None]], 1),
            torch.stack(post.writes, 1),
            *unpack(state),
            *log,
            *extra,
        )


class Execution:
    def __init__(self, actor, n, graph=True):
        self.actor = actor
        device = actor.device
        self.use = graph and device.type == "cuda"
        self.n = n
        self.bank = M.PlaceStream(actor.s.d.place, n, device)
        self.graph = None
        self.state = (
            actor.m.record.zero(n, device),
            torch.zeros(n, 256, device=device),
            actor.s.blank(n, torch.float32),
            torch.full((n, 4), -1, device=device, dtype=torch.long),
            *unpack(actor.m.belief.initial(n, device)),
        )

    def read(self, pos, t, episode):
        self.bank.read(pos[:, None], t[:, None], episode[:, None], torch.ones_like(pos)[:, None])
        return place_table(self.bank)

    def calculate(self, args):
        def forward(a):
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, cache_enabled=False, enabled=self.actor.device.type == "cuda"
            ):
                return self.actor.step(a)

        if not self.use:
            return forward(args)
        if self.graph is None:
            self.buffers = static_input(args)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward(self.buffers)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = forward(self.buffers)
        torch._foreach_copy_(self.buffers, args)
        self.graph.replay()
        return self.out

    def advance(self, frame, reward, term, act, first, ep, pos, prev, t, rand, save_rows=None):
        rec, bp, hist, old, *cs = self.state
        place = self.read(pos, t, ep)
        args = (frame, reward, term, act, first, ep, pos, prev, rec, bp, hist, old, place, *rand, *cs)
        snapshot = None if save_rows is None else tuple(a[save_rows].clone() for a in args)
        result = self.calculate(args)
        command, ix, prob, z, bc, rst, nxt, latest, ids, writes, *cs = result
        if self.actor.capture:
            size = 6 + 2 * len(self.actor.s.d.blocks)
            if save_rows is not None:
                snapshot = (*snapshot, *(q[save_rows].clone() for q in cs[-size:]))
            cs = cs[:-size]
        if self.actor.track and self.actor.bodies:
            self.observed_scores = cs.pop()
        self.state = (rst, nxt, latest, ids, *cs)
        self.bank.capture = [q[:, None] for q in writes.unbind(1)]
        self.bank.fix = self.actor.s.centres[ix][:, None]
        self.bank.commit()
        return command, ix, prob, z, bc, snapshot, place

    def state_dict(self):
        s = self.bank
        return dict(live=self.state, W=s.W, P=s.P, uid=s.uid, seen=s.seen, pending=s.pending, prior=s._prior)

    def restore(self, z):
        # Graph buffers must have the same dtypes on a fresh start and a restart.
        self.state = tuple(v.to(reference.dtype) for v, reference in zip(z["live"], self.state))
        s = self.bank
        s.W, s.P, s.uid, s.seen, s.pending = z["W"], z["P"], z["uid"], z["seen"], z["pending"]
        s._prior = z["prior"]
        s._prior_stamp = None


def randomness(B, seed, device):
    rng = torch.Generator(device=device).manual_seed(int(seed))

    def x(*shape):
        return torch.randn(B, *shape, device=device, generator=rng)

    return (
        x(81, 16),
        x(8),
        x(9, 64),
        torch.rand(B, device=device, generator=rng, dtype=torch.float64),
        -torch.empty((B, 17), device=device).exponential_(1.0, generator=rng).log(),
    )
