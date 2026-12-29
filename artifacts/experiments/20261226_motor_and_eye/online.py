"""Single-step physical loop for the query motor. Only the camera, instruction, pose and reward enter.

The public controls use a common exogenous crop tape. The optional
preparation check computes the provisional state *before* accessing
the current crop. It compares it with the masked parallel implementation.
"""

from context import M, MO, torch, F, MAZE
from stream import CONFIG


class Agent:
    def __init__(self, m, cfg, net, n, horizon, device, seed, entries=None):
        assert MAZE
        self.model, self.motor, self.cfg = m, net, cfg
        self.memory = m.denoiser.place
        self.f = self.memory.fields
        self.st = self.memory.store(n, horizon + 8, device, blank=8)
        self.cache = m.denoiser.new_cache()
        self.clock = 0
        self.last = torch.full((n, 1), -1, device=device, dtype=torch.long)
        self.pred = torch.zeros(n, 1, cfg["belief"]["width"], device=device)
        self.record = m.record.zero(n, device)
        self.carry = m.belief.initial(n, device)
        self.n = n
        self.device = device
        self.own = None
        self.stream = torch.arange(n, device=device)[:, None]
        self.dice = torch.Generator(device).manual_seed(10003 * seed + 17)
        self.offer = torch.Generator(device).manual_seed(10003 * seed + 83)
        self.gaze = torch.Generator(device).manual_seed(10003 * seed + 113)
        self.fixations = torch.randint(49, (horizon, n), device=device, generator=self.gaze)
        self.centres = M.CENTRES.to(device)
        self.entries = entries
        self.rolling = None
        if entries:
            net.entries = entries
        self.drift = []

    def run_belief(self, embed, c, command):
        b = self.model.belief
        x = b.tokens(embed, c["reward"], c["terminated"], command, c["felt"])
        kwargs = {"backend": "contiguous"} if self.device.type == "cuda" else {}
        return b(x, self.carry, **kwargs)

    def _world(self, c, values, fix, mem, run):
        den = self.model.denoiser
        code = torch.full_like(self.last, M.shortcut_code(7, 3, 8))
        with MO.Listen() as heard:
            _, keys = den.step(values, code, self.last, mem, fix, self.cache, c["position"], place=run)
        layers = []
        for b, (k, v) in zip(den.blocks, heard.heard[1::2], strict=True):
            # Streaming temporal keys are indexed by [batch*heads, time, key, channel].
            k, v = (z.unflatten(0, (self.n, -1)) for z in (k, v))
            layers.append((k.transpose(1, 2), v.transpose(1, 2), None) if b.temporal else (k, v, None))
        return layers, keys, den.cond(code, self.last)

    def _seen(self, c, codes, there, after, layers, cond):
        m = self.model.denoiser
        t = self.clock
        w = m.window
        row = torch.full_like(self.last, t + 8)
        phase = lambda r: F.pad((r[..., None] * m.f_time)[..., : -m.spatial], (0, m.spatial)).unsqueeze(-2)
        now = torch.full_like(row, t, dtype=torch.float32)
        lag = torch.arange(-w, 0, device=row.device)
        return MO.Seen(
            layers=layers,
            cond=cond,
            turn=phase(now),
            turns=phase(now[..., None] + lag),
            window=(torch.arange(w, -1, -1, device=row.device) <= t).expand(self.n, 1, -1),
            before=self.pred.float(),
            after=after.float(),
            codes=codes,
            there=there,
            row=row,
            start=torch.full_like(row, 8),
            pos=c["position"],
            tokens=M.NT + m.K,
        )

    def _offer(self, seen):
        if self.rolling is not None:
            assert self.entries
            return self.rolling.bank(self.motor, self.f, self.st, seen, self.offer)
        return self.motor.remember(self.f, self.st, seen, every=self.entries is None, draw=self.offer)

    def _prepare(self, c, p, v, source, mem):
        self.st.rekey(self.f, self.st.t)
        row = torch.full_like(self.last, self.st.t)
        fake = self.centres[torch.zeros_like(self.last)]
        run = M.PlaceRun(self.memory, self.st, self.stream, row, c["position"], c["world"], c["episode"], self.st.t)
        layers, _, conditions = self._world(c, source, fake, mem, run)
        # A placeholder has no entry in the real history. Current visual attention
        # and the early motor both mask every one of these fine slots.
        obs = M.Percept(p, source[1], v, fake)
        surprises = p.new_zeros(self.n, 1, self.f.moments["surprised"])
        codes, there = self.memory.organs(obs, c, 0, self.pred, surprises)
        now = self._seen(c, {n: x.half() for n, x in codes.items()}, there, self.pred, layers, conditions)
        bank = self._offer(now)
        ready = self.motor.prepare(self.f, now, bank, self.own)
        return ready, bank

    def finish_world(self, sense, c, body, sr, parts, fix, mem):
        run = self.memory.run(self.st, sense, c, 0, body, sr)
        return self._world(c, parts, fix, mem, run)

    @torch.no_grad()
    def step(self, c, verify=False, selector=None, forced=None, uniform=None):
        m = self.model
        t = self.clock
        st = self.st
        c = {
            **c,
            "ts": torch.full_like(self.last, t),
            "prev_action": self.last,
            "valid": torch.ones_like(self.last, dtype=torch.bool),
        }
        # Settle the previous action at the time of receipt. The present has no outcome yet.
        sr = m.outcome.surprise(self.pred, c["reward"], c["terminated"])
        if t:
            prior = {k: c[k].expand(-1, 2) for k in ("reward", "terminated", "valid", "first")}
            self.memory.settle(st, prior, 1, sr[:, 0])
        if t % 64 == 0:
            self.carry = (*self.carry[:-1], m.belief.recollection.past(st))
        p, v = m.perception.periphery(c["frames"])
        rin, hist = m.record.scan(p, c["first"], self.record)
        self.record = hist[:, -1]
        mem = m.belief.memory(self.pred), rin.to(torch.bfloat16) if self.device.type == "cuda" else rin
        source = M.context_noise((p, p.new_zeros(self.n, 1, 9, 64), v), 0.875, self.dice)
        first = bank = None
        if (verify or selector is not None) and self.motor.kind != "late":
            first, bank = self._prepare(c, p, v, source, mem)
        index = (
            self.fixations[t]
            if selector is None
            else selector(
                first[0] if first is not None else None,
                {k: c[k] for k in ("prev_action", "felt", "position", "first")},
                p,
                v,
                source,
                mem,
            )
        )
        fix = self.centres[index][:, None]
        fine = m.perception.sharp(M.crop(c["frames"][:, 0], fix[:, 0]))[:, None]
        sense = M.Percept(p, fine, v, fix)
        c["fixation"] = fix
        embed = m.belief.percept_embed(sense, hist)
        observed, _ = self.run_belief(embed, c, torch.zeros_like(self.last))
        body = observed[:, :1]
        parts = (source[0], source[1] + 0.875 * fine, source[2])
        layers, keys, conditions = self.finish_world(sense, c, body, sr, parts, fix, mem)
        codes, there = st.split(self.f, slice(st.t, st.t + 1))
        seen = self._seen(c, codes, there, body, layers, conditions)
        if bank is None:
            bank = self._offer(seen)
        if first is not None:
            after, past = self.motor.complete(self.f, seen, bank, first, self.own)
            anchor = first[0] if CONFIG[self.motor.kind][1] == "residual" else after
            logits = self.motor.out(self.motor.norm(anchor[:, :, 0] + self.motor.correct(after[:, :, 0]))).float()
            if verify:
                ref = self.motor.decide(self.f, seen, bank, self.own)
                d = float(abs(logits - ref.logits).max())
                z = float(abs(first[0] - ref.plan).max())
                self.drift.append((d, z))
                assert d < 0.001 and z < 0.001, (d, z)
        else:
            both = self.motor.decide(self.f, seen, bank, self.own)
            logits, past = both.logits, both.memory
        self.own = past
        act = logits.argmax(-1) if forced is None else forced
        if uniform is not None:
            assert forced is None
            p = logits.float().softmax(-1).cumsum(-1)
            act = (p < uniform.view(-1, 1, 1)).sum(-1).clamp_max(p.shape[-1] - 1)
        y, self.carry = self.run_belief(embed, c, act)
        if verify:
            torch.testing.assert_close(y[:, :1], body, rtol=0.005, atol=0.003)
        self.pred = y[:, 1:].float()
        self.last = act
        self.cache = m.denoiser.commit(self.cache, keys)
        st.t += 1
        self.clock += 1
        return act[:, 0], logits[:, 0], index
