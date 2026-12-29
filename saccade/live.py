"""The agent, living: one step of B lives at once, from what its senses deliver to a command (AGENT.md, decision 1).

    remember    what came of the last command joins the moment where it was given
    see         the coarse view, all of it; Mamba has foreseen what the frame should be like
    THINK       the motor's first layers, beside the world's pass over the coarse view, asking the whole memory
    LOOK        the eye chooses a window on what the world makes of the coarse view, and the sharp crop comes in; Mamba takes the frame in
    DECIDE      the motor's last layers, beside the world's pass over the whole frame; the command is drawn
    file        the moment takes its row in the memory; Mamba foresees what follows

A life ends with a death: waking up again in the same world isn't built yet (AGENT.md, decision 4). From Codex's player (20261227_aw1_refinement/play.py): the world's pass is made twice in full, as its rounded shortcut (the glimpse's tokens alone) moved the stored values.
"""
import torch

from saccade import gaze_rollout as GR, model as M, motor as MO, train as TR


class Agent:
    def __init__(self, model, cfg, motor, eye, n, seed, capacity=256):
        """motor: motor.Motor; eye: gaze_rollout.published's; n lives; seed: of its own draws."""
        self.model, self.cfg, self.motor, self.eye, self.dev, self.n = model, cfg, motor, eye, motor.start.device, n
        self.dice = {k: torch.Generator(self.dev).manual_seed(seed * 1_000_003 + i) for i, k in enumerate(("noise", "memories", "gaze", "command"))}
        self.memory, self.past, self.carry = M.PlaceStream(model.denoiser.place, n, self.dev, capacity), None, model.belief.initial(n, self.dev)
        self.cache, self.record = model.denoiser.new_cache(), model.record.zero(n, self.dev)
        self.foreseen, self.command = torch.zeros(n, 1, cfg["belief"]["width"], device=self.dev), torch.full((n, 1), -1, device=self.dev)

    def believe(self, embed, reward, ended, command):
        """Mamba takes in the frame, and then the command -> its state after each [B, 1, W], and what it carries on."""
        y, carry = self.model.belief(self.model.belief.tokens(embed, reward, ended, command), self.carry, backend="contiguous" if self.dev.type == "cuda" else None)
        return y[:, :1], y[:, 1:].float(), carry

    def given(self, P, belief, heard, pos, life):
        """What the motor is given of the frame (motor.Seen) with this belief about it, from the world's pass that it overheard."""
        den, st, t, w = self.model.denoiser, self.memory.rows, self.memory.rows.t, self.model.denoiser.window
        before = st.pos[:, t - 1:t] if t else pos
        c = dict(position=torch.cat([before, pos], 1), first=torch.full((self.n, 2), t == 0, device=self.dev), prev_action=self.command.expand(-1, 2),
                 valid=torch.ones(self.n, 2, dtype=torch.bool, device=self.dev), reward=torch.zeros(self.n, 2, device=self.dev), terminated=torch.zeros(self.n, 2, dtype=torch.bool, device=self.dev))
        codes, there = den.place.organs(P, c, 1, belief, belief.new_zeros(self.n, 1, den.place.fields.moments["surprised"]))
        layers = [(*(z.unflatten(0, (self.n, -1)).transpose(1, 2) for z in kv), None) if b.temporal else (*kv, None) for b, kv in zip(den.blocks, heard, strict=True)]
        k, tc, row = den.k_max, self.cfg["shortcut"]["context_signal"], torch.full((self.n, 1), t, device=self.dev)
        code = torch.full_like(row, M.shortcut_code(tc, k.bit_length() - 1, k))
        lag = torch.arange(-w, 0, device=self.dev)
        return MO.Seen(layers=layers, cond=den.cond(code, self.command), turn=MO.turning(den, row), turns=MO.turning(den, row[..., None] + lag),
                       window=(torch.arange(w, -1, -1, device=self.dev) <= t).expand(self.n, 1, -1), before=self.foreseen, after=belief.float(),
                       codes={n: z.to(st.codes.dtype) for n, z in codes.items()}, there=there, row=row, start=torch.zeros_like(row), pos=pos, tokens=M.NT + den.K)

    @torch.no_grad()
    def step(self, frames, reward, ended, pos, forced=None, look=None):
        """The screens [B, 63, 63, 3], the reward and the ending [B] that came with them, and where the motion sensor puts the body [B, 2] -> the next command [B], its logits, and
        the window looked at [B, 2]. forced, look: the command given, and the window looked at, in the place of its own."""
        m, den, st = self.model, self.model.denoiser, self.memory
        with TR.autocast(self.dev, self.cfg):
            reward, ended, pos = reward[:, None].float(), ended[:, None], pos[:, None]
            life, t = torch.arange(self.n, device=self.dev)[:, None], st.rows.t
            st.settle(reward, ended, self.command, m.outcome.surprise(self.foreseen, reward, ended))
            if t % m.belief.recollection.every == 0:
                self.carry = (*self.carry[:-1], m.belief.recollection.past(st.rows) if t else self.carry[-1])
            p, v = m.perception.periphery(frames[:, None])
            before, after = m.record.scan(p, torch.full((self.n, 1), t == 0, device=self.dev), self.record)
            told, tau = m.recall(self.foreseen, before), self.cfg["shortcut"]["context_signal"] / den.k_max
            blind = p.new_zeros(self.n, 1, M.G, den.inp[1].in_features)
            x = M.context_noise((p, blind, v), tau, self.dice["noise"])
            code = torch.full((self.n, 1), M.shortcut_code(self.cfg["shortcut"]["context_signal"], den.k_max.bit_length() - 1, den.k_max), device=self.dev)
            st.read(pos, life)

            def world(x, fix):
                heard = []
                return heard, den.step(tuple(z.to(p.dtype) for z in x), code, self.command, told, fix, self.cache, pos, place=st, heard=heard)[1]
            somewhere = torch.ones(self.n, 1, 2, dtype=torch.long, device=self.dev)
            first = self.given(M.Percept(p, None, v, None), self.foreseen, world(x, somewhere)[0], pos, life)
            fields = den.place.fields
            memories = self.motor.remember(fields, st.rows, first, draw=self.dice["memories"], entries=self.cfg["motor"]["entries_in_play"])
            thought = self.motor.think(fields, first, memories, self.past)
            u = torch.rand((self.n, 1), dtype=torch.float64, device=self.dev, generator=self.dice["gaze"])
            if look is None:                                             # (anywhere, at first)
                look = self.eye.centres[(u * len(self.eye.centres)).long()] if t == 0 else GR.look(self.eye, x[0], x[2], told[1], self.command, told[0], u, pos)
            fix = look.view(self.n, 1, 2)
            P = M.Percept(p, m.perception.sharp(M.crop(frames, fix[:, 0]))[:, None], v, fix)
            embed = m.belief.percept_embed(P, after)
            now, _, _ = self.believe(embed, reward, ended, torch.zeros_like(self.command))
            st.capture = []
            heard, kv = world((x[0], x[1] + tau * P.g, x[2]), fix)
            logits, self.past = self.motor.decide(fields, self.given(P, now, heard, pos, life), memories, thought, self.past)
            act = torch.multinomial(logits[:, 0].softmax(-1), 1, generator=self.dice["command"]) if forced is None else forced[:, None]
            st.commit(P, self.command, now)
            self.cache, self.record = den.commit(self.cache, kv), after[:, -1]
            _, self.foreseen, self.carry = self.believe(embed, reward, ended, act)
            self.command = act
        return act[:, 0], logits[:, 0], fix[:, 0]
