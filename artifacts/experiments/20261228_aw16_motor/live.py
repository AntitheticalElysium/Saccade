"""The agent, living in mazes: one step of n lives at once, from what its senses deliver to a command. saccade/live.py with a camera, and in the same order:

    remember    what came of the last command joins the moment where it was given
    see         the coarse view, all of it; Mamba has foreseen what the frame should be like
    THINK       the motor's first layers, beside the world's pass over the coarse view, asking the whole memory
    LOOK        the eye chooses a window on what the world makes of the coarse view, and the sharp crop comes in; Mamba takes the frame in
    DECIDE      the motor's last layers, beside the world's pass over the whole frame; the command is drawn
    file        the moment has its row in the memory; Mamba foresees what follows

What it senses: the picture with its depth, the reward, its camera's geometry (saccade/space.py: exact, as in AP1.6), its motion, and the colour asked for. Nothing else of the simulator.
"""
from aw16 import GR, M, MO, SP, TR, torch


class Rows(M.PlaceStore):
    """The memory of lives whose weights stand still: a moment's key is made once, and once more when what came of it has joined (the trainer makes them all again at each chunk)."""
    made = 0

    @torch.no_grad()
    def rekey(self, fields, stop, piece=None):
        if self.key is None:
            (n, cap, S, _), half = self.look.shape, dict(device=self.look.device, dtype=self.look.dtype)
            self.key, self.kin = torch.zeros(n, cap, S, fields.T, **half), torch.zeros(n, cap, fields.M, **half)
        s = slice(max(0, self.made - 1), stop)
        self.key[:, s] = fields.thing(self.look[:, s], self.sharp[:, s], self.at[:, s].long()).to(self.key.dtype)
        self.kin[:, s] = fields.moment(*self.split(fields, s)).to(self.kin.dtype)
        self.made = stop


class Eye:
    """A checkpoint's published eye, as it is used: at the inference share, or anywhere if no release serves one (saccade/gaze_rollout.py, published and look)."""

    def __init__(self, model, cfg, state):
        r, dev = cfg["fixation"]["predictive_eye"], model.belief.memory_out.weight.device
        head = GR.LookHead(2 * cfg["denoiser"]["width"], r["hidden"]).to(dev).eval().requires_grad_(False)
        head.load_state_dict(state["published"])
        val = lambda x: torch.tensor(float(x), device=dev)
        self.den, self.signal = model.denoiser, cfg["shortcut"]["context_signal"]
        self.all = GR.Rollout(model, head, state["mean"].to(dev), state["std"].to(dev), val(r["temperature"]), val(r["inference_share"] * bool(state["served_version"])), r["record_tile"], False)

    def __call__(self, p, v, record, command, belief, u, pos):
        """One look: the coarse view p, v as the context signal leaves it, the record, the last command, Mamba's memory tokens, u [n, 1] the draw, pos where the body is -> the windows' centres [n, 1, 2]."""
        den, e = self.den, self.all
        code = torch.full_like(command, M.shortcut_code(self.signal, den.k_max.bit_length() - 1, den.k_max))
        a = den.time_angles(pos.new_zeros((), dtype=torch.float), pos).unsqueeze(-3)
        windows = GR.take_windows(GR.current_tokens(den, GR.physical_base(den, p, v, record, code, command), belief, e.rotary, (a.cos(), a.sin())), e.windows)
        with torch.autocast(p.device.type, enabled=False):
            prob = GR.probabilities(e.head, windows, e.mean, e.std, e.temperature, e.mixture)
            return e.centres[torch.searchsorted(prob.double().cumsum(-1), u.contiguous()).clamp_max(len(e.centres) - 1)]


class Agent:
    EVERY = 64                                                           # steps between two renewals of what Mamba may ask, as in its training

    def __init__(self, model, cfg, motor, eye, n, steps, seed):
        """motor: MO.Motor; eye: Eye; n lives of at most `steps` steps; seed: of its own draws."""
        self.model, self.cfg, self.motor, self.eye, self.dev, self.n, den = model, cfg, motor, eye, motor.start.device, n, model.denoiser
        self.dice = {k: torch.Generator(self.dev).manual_seed(seed * 1_000_003 + i) for i, k in enumerate(("noise", "memories", "gaze", "command"))}
        self.blank = cfg["data"]["context_prefix"]                       # (a life begins at this row, as in the training's store)
        self.memory, self.past, self.carry = Rows(den.place, n, steps + self.blank, self.dev, self.blank), None, model.belief.initial(n, self.dev)
        self.cache, self.record = den.new_cache(), model.record.zero(n, self.dev)
        self.foreseen, self.command = torch.zeros(n, 1, cfg["belief"]["width"], device=self.dev), torch.full((n, 1), -1, device=self.dev)
        self.lane = torch.arange(n, device=self.dev)[:, None]

    def believe(self, embed, c, command):
        """Mamba takes in the frame, and then the command -> its state after each [n, 1, W], and what it carries on."""
        x = self.model.belief.tokens(embed, c["reward"], c["terminated"], command, c["felt"])
        y, carry = self.model.belief(x, self.carry, backend="contiguous" if self.dev.type == "cuda" else None)
        return y[:, :1], y[:, 1:].float(), carry

    def world(self, x, told, fix, c, place):
        """The world's pass over the frame, in its context role -> what the motor overhears of it, layer by layer, and the pass's own keys and values, for the frames to come."""
        den = self.model.denoiser
        with MO.Listen() as ear:                                         # (heard: [n, H, m, 64] in a spatial layer, [n H, 1, m, 64] in a temporal one; every second time to every token)
            kv = den.step(tuple(z.to(told[1].dtype) for z in x), self.code, self.command, told, fix, self.cache, c["position"], place=place)[1]
        layers = [[z.unflatten(0, (self.n, -1)) for z in q] for q in ear.heard[1::2]]
        return [(*(z.transpose(1, 2) if b.temporal else z for z in q), None) for b, q in zip(den.blocks, layers, strict=True)], kv

    def given(self, P, belief, c, layers):
        """What the motor is given of the frame (motor.Seen), with this belief about it."""
        den, st, t = self.model.denoiser, self.memory, self.memory.t - self.blank
        codes, there = den.place.organs(P, c, 0, belief, belief.new_zeros(self.n, 1, den.place.fields.moments["surprised"]))
        now, w, row = torch.full((self.n, 1), t, device=self.dev), den.window, torch.full((self.n, 1), st.t, device=self.dev)
        return MO.Seen(layers=layers, cond=den.cond(self.code, self.command), turn=MO.turning(den, now), turns=MO.turning(den, now[..., None] + torch.arange(-w, 0, device=self.dev)),
                       window=(torch.arange(w, -1, -1, device=self.dev) <= t).expand(self.n, 1, -1), before=self.foreseen, after=belief.float(),
                       codes={k: z.to(st.codes.dtype) for k, z in codes.items()}, there=there, row=row, start=torch.full_like(row, self.blank), pos=c["position"], tokens=M.NT + den.K)

    @torch.no_grad()
    def step(self, frames, reward, pos, asked, forced=None, look=None):
        """The pictures [n, 63, 63, 4], the reward [n] that came with them, the camera's geometry [n, SIZE] and the colour asked for [n, 3] -> the next command [n], its logits, and the window
        looked at [n, 2]. forced, look: the command given, and the window looked at, in the place of its own."""
        m, den, st, t, n = self.model, self.model.denoiser, self.memory, self.memory.t - self.blank, self.n
        tau, one = self.cfg["shortcut"]["context_signal"] / den.k_max, torch.ones(n, 1, dtype=torch.long, device=self.dev)
        self.code = one * M.shortcut_code(self.cfg["shortcut"]["context_signal"], den.k_max.bit_length() - 1, den.k_max)
        c = dict(reward=reward[:, None].float(), terminated=one == 0, position=pos[:, None], felt=torch.cat([SP.motion(pos), asked], -1)[:, None], prev_action=self.command,
                 first=(one == 1) & (t == 0), valid=one == 1, episode=one, world=one)
        with TR.autocast(self.dev, self.cfg):
            came = m.outcome.surprise(self.foreseen, c["reward"], c["terminated"])
            if t:
                den.place.settle(st, {k: c[k].expand(-1, 2) for k in ("reward", "terminated", "prev_action", "valid", "first")}, 1, came[:, 0])
            if t % self.EVERY == 0:
                self.carry = (*self.carry[:-1], m.belief.recollection.past(st))
            p, v = m.perception.periphery(frames[:, None])
            before, after = m.record.scan(p, c["first"], self.record)
            told = m.belief.memory(self.foreseen), before.to(p.dtype)
            x = M.context_noise((p.float(), torch.zeros(n, 1, M.G, den.inp[1].in_features, device=self.dev), v.float()), tau, self.dice["noise"])
            st.rekey(den.place.fields, st.t)
            somewhere = torch.ones(n, 1, 2, dtype=torch.long, device=self.dev)                                      # (the thought sees no glimpse, wherever it is said to be)
            layers, _ = self.world(x, told, somewhere, c, M.PlaceRun(den.place, st, self.lane, one * st.t, c["position"], c["world"], c["episode"], st.t))
            seen = self.given(M.Percept(p, None, v, None), self.foreseen, c, layers)
            memories = self.motor.remember(den.place.fields, st, seen, draw=self.dice["memories"], entries=self.cfg["motor"]["entries_in_play"])
            thought = self.motor.think(den.place.fields, seen, memories, self.past)
            u = torch.rand((n, 1), dtype=torch.float64, device=self.dev, generator=self.dice["gaze"])
            if look is None:                                             # (anywhere, at first)
                look = self.eye.all.centres[(u * len(self.eye.all.centres)).long()] if t == 0 else self.eye(x[0].to(p.dtype), x[2].to(p.dtype), told[1], self.command, told[0], u, c["position"])
            fix = look.view(n, 1, 2)
            P = M.Percept(p, m.perception.sharp(M.crop(frames, fix[:, 0]))[:, None], v, fix)
            embed = m.belief.percept_embed(P, after)
            now, _, _ = self.believe(embed, c, torch.zeros_like(self.command))
            layers, kv = self.world((x[0], x[1] + tau * P.g.float(), x[2]), told, fix, c, den.place.run(st, P, {**c, "fixation": fix}, 0, now, came))
            logits, self.past = self.motor.decide(den.place.fields, self.given(P, now, c, layers), memories, thought, self.past)
            act = torch.multinomial(logits[:, 0].softmax(-1), 1, generator=self.dice["command"]) if forced is None else forced[:, None]
            self.cache, self.record, st.t = den.commit(self.cache, kv), after[:, -1], st.t + 1
            _, self.foreseen, self.carry = self.believe(embed, c, act)
            self.command = act
        return act[:, 0], logits[:, 0], fix[:, 0]
