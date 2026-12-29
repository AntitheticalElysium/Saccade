"""Classic rollout with the trained layout and a full causal reference.

After trained GPU calibration the nine-token shortcut is diagnostic only.
During scoring the full observed frame precedes the single actual commit.
"""

from context import M, torch, F, GR
from online import Agent
from stream import CONFIG
from look_rank import Rank
from assay import eye


class Observation(M.PlaceRun):
    def __call__(self, i, z):
        k = i // self.mem.share
        if k not in self.reads:
            self.states[k] = z
        return super().__call__(i, z)


class Sight:
    def __init__(self, m, ck, channel="predictive", learned=None):
        self.device = next(m.parameters()).device
        self.m = m
        self.role = channel
        self.predictive = eye(ck, self.device) if ck is not None else None
        if channel not in ("uniform", "predictive"):
            assert channel in ("image", "belief", "intent")
            self.net = Rank(1).eval().requires_grad_(False).to(self.device)
            self.net.load_state_dict(learned["readouts"][channel, learned["seeds"][0]])
            self.norm = {k: tuple(a.to(self.device) for a in vals) for k, vals in learned["params"].items()}
            self.temp = learned["temperature"]
        den = m.denoiser
        i = torch.arange(M.N, device=self.device)
        pos = torch.cat([(i % 9)[:, None] * den.f_space, (i // 9)[:, None] * den.f_space], -1)
        angle = torch.cat([pos, pos.new_zeros(1 + den.K, pos.size(1))], 0)[None, None, None]
        self.rotary = angle.cos(), angle.sin()
        self.candidates = M.WINDOWS.to(self.device)

    def choose(self, prev, pos, source, mem, belief, plan, u, clock):
        if clock == 0 or self.role == "uniform":
            return (u * 49).long().clamp(max=48)
        den = self.m.denoiser
        code = torch.full_like(prev, M.shortcut_code(7, 3, 8))
        base = GR.physical_base(den, source[0], source[2], mem[1], code, prev)
        ang = den.time_angles(torch.zeros((), device=self.device), pos).unsqueeze(-3)
        tokens = GR.current_tokens(den, base, mem[0], self.rotary, (ang.cos(), ang.sin()))
        w = GR.take_windows(tokens, self.candidates)
        with torch.autocast(self.device.type, enabled=False):
            if self.role == "predictive":
                p = self.predictive(w)
            else:
                x = (w.half().float() - self.norm["features"][0]) / self.norm["features"][1]
                ctx = x.new_zeros(len(x), 1, 512)
                if self.role != "image":
                    mu, std = self.norm[self.role]
                    content = belief[:, 0] if self.role == "belief" else plan[:, 0, 0]
                    ctx[:, 0, :256] = (content.float() - mu) / std
                score = self.net(x, ctx)[:, 0, :, 0]
                p = (score / self.temp).softmax(-1)
            return torch.searchsorted(p.double().cumsum(-1), u[:, None]).flatten().clamp_max(48)


class Player(Agent):
    """Single-life rollout. Discard everything after the first terminal action."""

    def __init__(self, m, cfg, actor, sight, n, horizon, seed=130, entries=8192):
        self.model = self.m = m
        self.motor, self.cfg = actor, cfg
        self.memory = m.denoiser.place
        self.f = self.memory.fields
        self.device = dev = next(actor.parameters()).device
        self.n = n
        self.clock = 0
        self.st = self.memory.store(n, horizon + 8, dev, blank=8)
        self.cache = m.denoiser.new_cache()
        self.last = torch.full((n, 1), -1, device=dev, dtype=torch.long)
        self.location = torch.zeros(n, 1, 2, device=dev, dtype=torch.long)
        self.pred = torch.zeros(n, 1, cfg["belief"]["width"], device=dev)
        self.record = m.record.zero(n, dev)
        self.carry = m.belief.initial(n, dev)
        self.own = None
        self.stream = torch.arange(n, device=dev)[:, None]
        self.dice = torch.Generator(dev).manual_seed(seed * 10003 + 17)
        self.offer = torch.Generator(dev).manual_seed(seed * 10003 + 83)
        self.gaze = torch.rand(
            horizon,
            n,
            device=dev,
            generator=torch.Generator(dev).manual_seed(seed * 10003 + 113),
            dtype=torch.float64,
        )
        self.act_u = torch.rand(
            horizon,
            n,
            device=dev,
            generator=torch.Generator(dev).manual_seed(seed * 10003 + 661),
            dtype=torch.float64,
        )
        self.centres = M.CENTRES.to(dev)
        self.entries = entries
        self.rolling = None
        if entries:
            actor.entries = entries
        self.sight = sight
        self.errors = []

    def run_belief(self, embed, c, command):
        tokens = self.m.belief.tokens(embed, c["reward"], c["terminated"], command)
        extra = {"backend": "contiguous"} if self.device.type == "cuda" else {}
        return self.m.belief(tokens, self.carry, **extra)

    def current(self, sense, c, body):
        # The batch encoder takes a difference with the position to its
        # left. Supply that frame explicitly. Calling with prefix zero in
        # Craftax yields a length-zero motion tensor.
        pair = {
            k: v.expand(-1, 2)
            for k, v in c.items()
            if k in ("first", "prev_action", "valid", "reward", "terminated")
        }
        pair["position"] = torch.cat([self.location, c["position"]], 1)
        dummy = body.new_zeros(self.n, 1, self.f.moments["surprised"])
        codes, present = self.memory.organs(sense, pair, 1, body, dummy)
        assert all(z.size(1) == 1 for z in codes.values())
        return {k: v.to(self.st.codes.dtype) for k, v in codes.items()}, present

    def full(self, c, x, fix, mem):
        sim = Observation(
            self.memory,
            self.st,
            self.stream,
            torch.full_like(self.last, self.st.t),
            c["position"],
            c["world"],
            c["episode"],
            self.st.t,
        )
        sim.states = {}
        return super()._world(c, x, fix, mem, sim), sim.states

    def fine(self, prior, z, c, fix, source):
        (layers, cache, cond), coarse = prior
        den = self.m.denoiser
        ix = M.window(fix)
        time = den.time_angles(
            torch.tensor(float(self.clock), device=self.device), c["position"], fix, glimpse=True
        )
        angle = torch.cat([(ix % 9)[..., None] * den.f_space, (ix // 9)[..., None] * den.f_space], -1)
        g = den.inp[1](z) + den.pos[ix] + den.kind[1]
        mod = F.silu(cond)
        out, kv, states = [], [], {}

        def put(w, b):
            u = w.size(-2) - (M.NT + den.K) + M.N
            return torch.cat([w[..., :u, :], b, w[..., u + M.G :, :]], -2)

        for i, (b, (wk, wv, ok)) in enumerate(zip(den.blocks, layers, strict=True)):
            sh, sc, gate, sh2, sc2, gate2 = b.mod(mod).unsqueeze(2).chunk(6, -1)
            q, k, v = b.attn.project(b.n1(g) * (1 + sc) + sh, time if b.temporal else angle)
            if b.temporal:
                kv.append((put(cache[len(kv)][0], k), put(cache[len(kv)][1], v)))
            k, v = put(wk, k), put(wv, v)
            out.append((k, v, ok))
            if b.temporal:
                shape = q.shape
                r = F.scaled_dot_product_attention(*(t.transpose(1, 2).flatten(0, 1) for t in (q, k, v)))
                res = b.attn.out(r.unflatten(0, (shape[0], shape[2])).permute(0, 2, 3, 1, 4).flatten(-2))
            else:
                res = b.attn.attend(q, k, v)
            g = g + gate * res
            if i % self.memory.share == 0:
                s = i // self.memory.share
                states[s] = torch.cat([coarse[s][:, :, : M.N], g], 2)
            g = g + gate2 * b.mlp(b.n2(g) * (1 + sc2) + sh2)
        return (out, kv, cond), states

    def append(self, c, sense, codes, there, states):
        ledger = self.st
        at = slice(ledger.t, ledger.t + 1)
        ledger.append(
            at,
            sense,
            c["position"],
            c["world"],
            c["episode"],
            torch.cat(list(codes.values()), -1),
            torch.stack(list(there.values()), -1),
        )
        ledger.quality[:, at] = self.memory.context
        for s, h in states.items():
            ledger.value[s, :, at] = self.memory.value(s, h, sense.fix, ledger.slots).to(ledger.value.dtype)
        ledger.t += 1

    @torch.no_grad()
    def advance(self, rgb, reward, done, pos, forced=None, fixation=None, verify=False, whole=True, sample=True):
        t, dev = self.clock, self.device
        assert self.st.t == t + 8
        c = dict(
            prev_action=self.last,
            episode=self.stream,
            world=self.stream,
            valid=torch.ones_like(self.last, dtype=torch.bool),
            first=torch.full_like(self.last, t == 0, dtype=torch.bool),
            reward=reward[:, None],
            terminated=done[:, None],
            position=pos[:, None],
            ts=torch.full_like(self.last, t),
        )
        if t:
            sr = self.m.outcome.surprise(self.pred, c["reward"], c["terminated"])
            prefix = {k: c[k].expand(-1, 2) for k in ("prev_action", "valid", "first", "reward", "terminated")}
            self.memory.settle(self.st, prefix, 1, sr[:, 0])
        if t % 64 == 0:
            self.carry = (*self.carry[:-1], self.m.belief.recollection.past(self.st))
        self.st.rekey(self.f, self.st.t)
        p, v = self.m.perception.periphery(rgb[:, None])
        before, updated = self.m.record.scan(p, c["first"], self.record)
        self.record = updated[:, -1]
        mem = self.m.belief.memory(self.pred), before.bfloat16() if dev.type == "cuda" else before
        blank = p.new_zeros(self.n, 1, 9, 64)
        source = M.context_noise((p, blank, v), 0.875, self.dice)
        source = tuple(z.to(like.dtype) for z, like in zip(source, (p, blank, v)))
        placeholder = self.centres[torch.zeros_like(self.last)]
        s = M.Percept(p, blank, v, placeholder)
        codes, there = self.current(s, c, self.pred)
        # No view of the crop has been read. The same old options are used
        # after acquisition whether the controller has a proposal or not.
        need = self.motor.kind != "late"
        prior = first = plan = None
        if need:
            prior = self.full(c, source, placeholder, mem)
            (layers, _, cond), _ = prior
        else:
            layers, cond = [], None
        seen = self._seen(c, codes, there, self.pred, layers, cond)
        offered = self._offer(seen)
        # The packed actor was trained as a single SDPA. A different
        # kernel shape can move the provisional activations in bfloat16.
        # Run its original mask with only placeholders available. Discard
        # the dummy second state. The factual first state is compared
        # against this saved proposal after acquisition.
        native_packed = whole and self.motor.kind == "packed"
        if native_packed:
            plan = self.motor.decide(self.f, seen, offered, self.own).plan
        elif need:
            first = self.motor.prepare(self.f, seen, offered, self.own)
            plan = first[0]
        ix = (
            self.sight.choose(self.last, c["position"], source, mem, self.pred, plan, self.gaze[t], t)
            if fixation is None
            else fixation
        )
        fix = self.centres[ix][:, None]
        g = self.m.perception.sharp(M.crop(rgb, fix[:, 0]))[:, None]
        sense = M.Percept(p, g, v, fix)
        embed = self.m.belief.percept_embed(sense, updated)
        body = self.run_belief(embed, c, torch.zeros_like(self.last))[0][:, :1]
        parts = source[0], (source[1] + 0.875 * g).to(g.dtype), source[2]
        (layers, keys, cond), states = (
            self.full(c, parts, fix, mem) if whole or not need else self.fine(prior, parts[1], c, fix, source)
        )
        codes, there = self.current(sense, c, body)
        seen = self._seen(c, codes, there, body, layers, cond)
        if need and not native_packed:
            after, past = self.motor.complete(self.f, seen, offered, first, self.own)
            seed = first[0] if CONFIG[self.motor.kind][1] == "residual" else after
            logits = self.motor.out(self.motor.norm(seed[:, :, 0] + self.motor.correct(after[:, :, 0]))).float()
        else:
            q = self.motor.decide(self.f, seen, offered, self.own)
            logits, past = q.logits, q.memory
            if native_packed:
                torch.testing.assert_close(q.plan, plan, atol=0.0, rtol=0.0)
        if verify:
            (direct, refcache, refcond), reference = self.full(c, parts, fix, mem)
            match = self._seen(c, codes, there, body, direct, refcond)
            answer = self.motor.decide(self.f, match, offered, self.own)
            delta = float((answer.logits - logits).abs().max())
            initial = 0 if not need else float((answer.plan - plan).abs().max())
            layers_max = max(
                float((x.float() - z.float()).abs().max())
                for k, (chunk1, chunk2) in enumerate(zip(layers, direct))
                for x, z in zip(chunk1[:2], chunk2[:2])
            )
            cache_max = max(
                float((x.float() - z.float()).abs().max()) for a, b in zip(keys, refcache) for x, z in zip(a, b)
            )
            stored = max(
                float((x[:, :, : M.N + M.G].float() - reference[k][:, :, : M.N + M.G].float()).abs().max())
                for k, x in states.items()
            )
            self.errors.append([initial, delta, layers_max, cache_max, stored])
            assert delta < 0.04 and initial < 0.12 and layers_max < 0.12 and cache_max < 0.12 and stored < 0.24, (
                self.errors[-1]
            )
            for k in self.f.NEXT:
                assert not there[k].any()
            torch.testing.assert_close(
                codes["moved"].float(), (c["position"] - self.location).float() * (t != 0), atol=0.0, rtol=0.0
            )
        self.append(c, sense, codes, there, states)
        self.own = past
        if forced is None:
            if sample:
                dist = logits[:, 0].softmax(-1).double().cumsum(-1)
                a = (dist < self.act_u[t, :, None]).sum(-1).clamp_max(dist.shape[-1] - 1)[:, None]
            else:
                a = logits.argmax(-1)
        else:
            a = forced[:, None]
        y, self.carry = self.run_belief(embed, c, a)
        if verify:
            torch.testing.assert_close(y[:, :1], body, atol=0.001, rtol=0.005)
        self.pred = y[:, 1:].float()
        self.last = a
        self.cache = self.m.denoiser.commit(self.cache, keys)
        self.location = pos[:, None].clone()
        self.clock += 1
        return a[:, 0], logits[:, 0], ix, body[:, 0]
