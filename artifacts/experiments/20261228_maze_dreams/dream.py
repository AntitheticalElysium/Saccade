"""AP1.6 dreams with a moving camera (PLAN.md): it lives a recorded maze for a while, then goes on by itself. It is told the commands and what it is asked for, and sees nothing more.

A dreamt step, the one that a camera lacked (20261222_shift_audit/AUDIT.md, 10):
    move       the body's motion is drawn from the movement head, and carries the camera
    draw       the coarse view is drawn from noise, asking the memory what should be seen from there; it looks somewhere; the sharp crop is drawn
    measure    each cell's distance is read from what was drawn: where the view will lie in the memory
    be paid    the reward is drawn from what was foreseen and what was drawn
    take in    as in life, by the same code: Mamba takes the frame in, and the moment is filed, in the dream's own copy of the memory
"""
import copy, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "20261228_aw16_motor"))
from aw16 import D, M, SP, TR, np, torch                                 # (first: it puts AP1.6's package in its place)
from live import Rows

SOURCES = "memory", "window", "record", "belief"                        # what brings the past into a picture: the filed moments, the last four frames, the screen record, Mamba's state
P, FOCAL, CENTRE = 8, 32 / np.tan(np.radians(40)), 32.                   # the frames before a life; the corpus's camera (20261222_maze_3d/convert.py)


class Reads(M.PlaceRun):
    """The memory, as the several passes that draw one frame ask it: each with its own questions."""

    def __call__(self, i, x):
        if i % self.mem.share == 0:
            self.reads.pop(i // self.mem.share, None)
        return super().__call__(i, x)


def moved(at, rot, motion):
    """The camera after a motion (forward, left, turn to the left) of the body that carries it, upright: positions [n, 3], rotations [n, 3, 3] (its axes in the world)."""
    (f, l, turn), ahead = motion.T, -rot[:, :2, 2] / np.linalg.norm(rot[:, :2, 2], axis=1, keepdims=True)
    at = at + np.concatenate([f[:, None] * ahead + l[:, None] * np.stack([-ahead[:, 1], ahead[:, 0]], 1), np.zeros((len(at), 1))], 1)
    c, s, o = np.cos(turn), np.sin(turn), np.zeros(len(at))
    return at, np.stack([np.stack([c, -s, o], 1), np.stack([s, c, o], 1), np.stack([o, o, o + 1], 1)], 1) @ rot


class Life:
    """n lives side by side, a frame at a time: `see` a real one or `dream` one, then `act`. AW1.6's living agent (live.py) without its motor."""
    EVERY = 64                                                           # steps between two renewals of what Mamba may ask, as in its training

    def __init__(self, model, cfg, n, steps, seed):
        self.model, self.cfg, self.n, den, dev = model, cfg, n, model.denoiser, model.belief.memory_out.weight.device
        self.dev, self.memory, self.carry = dev, Rows(den.place, n, steps + P, dev, P), model.belief.initial(n, dev)
        self.cache, self.record, self.one = den.new_cache(), model.record.zero(n, dev), torch.ones(n, 1, dtype=torch.long, device=dev)
        self.foreseen, self.command, self.lane = torch.zeros(n, 1, cfg["belief"]["width"], device=dev), -self.one, torch.arange(n, device=dev)[:, None]
        self.tau, self.lived, self.closed, self.doubted = cfg["shortcut"]["context_signal"] / den.k_max, (), None, False
        self.seed(seed)
        if not hasattr(den, "said"):                                     # (the last layer's tokens, which the movement head reads)
            den.said = None
            den.blocks[-1].register_forward_hook(lambda _, x, y: setattr(den, "said", y[0]))

    def seed(self, seed):
        self.dice, self.looks = torch.Generator(self.dev).manual_seed(seed), np.random.default_rng(seed)

    def fork(self, steps, seed, lived=(), doubted=False):
        """The same life, with a memory of its own, and room for `steps` more. lived: the SOURCES that stay as life left them, whatever it dreams from here on. doubted: what it dreams is filed for what it is, drawn
        from pure noise: with the quality that training gives to a pass without any signal (shortcut.ramp), a ninth of what a moment that was seen is worth."""
        z = copy.copy(self)
        z.lived, z.closed, z.doubted = lived, self.memory.t, doubted
        z.memory = self.memory.clone(self.memory.t + steps)
        z.memory.made = 0                                                # (its keys are made again)
        z.seed(seed)
        return z

    @torch.no_grad()
    def recall(self, other):
        """It remembers another life's moments in the place of its own (other: [n], whose)."""
        st = self.memory
        for k in st.ROWS:
            setattr(st, k, getattr(st, k)[other])
        st.value, st.key, st.made = st.value[:, other], None, 0
        self.carry = (*self.carry[:-1], self.model.belief.recollection.past(st))

    def believe(self, command):
        """Mamba takes in the frame, and then the command -> its state after each [n, 1, W], and what it carries on."""
        x = self.model.belief.tokens(self.embed, self.c["reward"], self.c["terminated"], command, self.c["felt"])
        y, carry = self.model.belief(x, self.carry, backend="contiguous" if self.dev.type == "cuda" else None)
        return y[:, :1], y[:, 1:].float(), carry

    @torch.no_grad()
    def act(self, command):
        """The command [n] is given, and Mamba foresees what follows."""
        self.command = command[:, None]
        if "belief" in self.lived and self.memory.t > self.closed:
            return
        with TR.autocast(self.dev, self.cfg):
            _, self.foreseen, self.carry = self.believe(self.command)

    def code(self, signal):
        """The label of a pass at this signal, at the finest step."""
        k = self.model.denoiser.k_max
        return self.one * M.shortcut_code(signal, k.bit_length() - 1, k)

    def told(self, like):
        return self.model.belief.memory(self.foreseen), self.record[:, None].to(like)

    def take(self, x, reward, place, asked):
        """The frame x is there, real or dreamt, with the reward that came along: the memory learns what came of the last command, Mamba takes the frame in, and the moment is filed."""
        m, den, st, t = self.model, self.model.denoiser, self.memory, self.memory.t - P
        self.c = c = dict(reward=reward[:, None].float(), terminated=self.one == 0, position=place[:, None], felt=torch.cat([SP.motion(place), asked], -1)[:, None], prev_action=self.command,
                          first=(self.one == 1) & (t == 0), valid=self.one == 1, episode=self.one, world=self.one, fixation=x.fix)
        came = m.outcome.surprise(self.foreseen, c["reward"], c["terminated"])
        if t and not ("memory" in self.lived and st.t == self.closed):    # (nor does the last real moment then learn what came of it in the dream: Codex)
            den.place.settle(st, {k: c[k].expand(-1, 2) for k in ("reward", "terminated", "prev_action", "valid", "first")}, 1, came[:, 0])
        if t % self.EVERY == 0 and "memory" not in self.lived:
            self.carry = (*self.carry[:-1], m.belief.recollection.past(st))
        after = m.record.scan(x.p, c["first"], self.record)[1]
        self.embed, told = m.belief.percept_embed(x, after), self.told(x.p.dtype)
        run = den.place.run(st, x, c, 0, self.believe(torch.zeros_like(self.command))[0], came)
        now = tuple(z.to(told[1].dtype) for z in M.context_noise(tuple(z.float() for z in x.parts()), self.tau, self.dice))
        new = den.step(now, self.code(self.cfg["shortcut"]["context_signal"]), self.command, told, x.fix, self.cache, c["position"], place=run)[1]
        self.tokens, self.place = den.said[:, 0], place
        if "window" not in self.lived:
            self.cache = den.commit(self.cache, new)
        if "record" not in self.lived:
            self.record = after[:, -1]
        if self.doubted:
            st.quality[:, st.t] = math.log(self.cfg["shortcut"]["ramp"][1])
        if "memory" in self.lived:
            st.world[:, st.t] = -1                                       # (filed, but of no world: nobody finds it)
        st.t += 1

    def look(self):
        return torch.as_tensor(D.fixation_prior(self.looks, (self.n, 1)), device=self.dev)

    def picture(self, p, v):
        """A coarse view in pixels [n, 63, 63, 3], from 0 to 1: what trans-saccadic prediction expects to find there."""
        m, every = self.model, torch.arange(M.N, device=self.dev).expand(self.n, 1, -1)
        x = m.pixels.mean(m.tsp.predict(self.foreseen, p, v, every)).float().view(self.n, 9, 9, 7, 7, -1).transpose(2, 3).reshape(self.n, 63, 63, -1)
        return (x[..., :3].clamp(-1, 1) + 1) / 2

    def expect(self, place):
        """The view expected from the camera's place, drawn by nothing: the mean of all that could be seen, in one pass from pure noise -> its picture; and the memory, as this frame's passes ask it."""
        den, st, like = self.model.denoiser, self.memory, self.foreseen.new_zeros(())
        st.rekey(den.place.fields, st.t)
        ask, told = Reads(den.place, st, self.lane, self.one * st.t, place[:, None], self.one, self.one, st.t), self.told(like.dtype)
        dp, dg, dv = (q.in_features for q in den.inp)
        noise = [torch.randn(s, device=self.dev, generator=self.dice) for s in ((self.n, 1, M.N, dp), (self.n, 1, M.G, dg), (self.n, 1, dv))]
        x = den.step(noise, self.code(0), self.command, told, 1 + 0 * self.one[..., None].expand(-1, -1, 2), self.cache, place[:, None], place=ask)[0]
        clamp = self.cfg["perception"]["tanh_clamp"]
        return self.picture(x[0].float().clamp(-clamp, clamp), x[2].float().clamp(-clamp, clamp)), ask, told

    @torch.no_grad()
    def imagine(self, place):
        """The view expected from any place, straight from here: its picture. Nothing is taken in."""
        with TR.autocast(self.dev, self.cfg):
            return self.expect(place)[0]

    @torch.no_grad()
    def see(self, frames, reward, camera, place, asked, foresee=False):
        """A real frame [n, 63, 63, 4], the reward that came with it [n], the camera (its position, its rotation), its geometry [n, SIZE], and the colour asked for [n, 3]. foresee: -> the picture that
        was expected, once the camera's place was known (`expected`), and what this agent makes of the real view (`drawn`): none of its dreams can be truer than that."""
        m, fix, out = self.model, self.look(), {}
        with TR.autocast(self.dev, self.cfg):
            p, v = m.perception.periphery(frames[:, None])
            if foresee:
                out = dict(expected=self.expect(place)[0], drawn=self.picture(p, v))
            self.camera = camera
            self.take(M.Percept(p, m.perception.sharp(M.crop(frames, fix[:, 0]))[:, None], v, fix), reward, place, asked)
        return out

    @torch.no_grad()
    def dream(self, asked, turn=None, camera=None):
        """The next frame, dreamt. asked [n, 3]: the colour asked for by then. It may be told its true turn [n], or the camera's true (position, rotation, motion). -> the picture drawn and the one expected, the
        chance of a reward and the reward drawn [n]."""
        m, fix = self.model, self.look()
        with TR.autocast(self.dev, self.cfg):
            if camera is None:
                motion = m.movement.sample(self.tokens, self.command[:, 0], SP.motion(self.place), self.dice).double().cpu().numpy()
                motion[:, 2] = motion[:, 2] if turn is None else turn
                camera = (*moved(*self.camera, motion), motion)
            self.camera = camera[:2]

            def geometry(distance):
                g = SP.camera(*self.camera, distance, FOCAL, CENTRE, 7)
                g[:, -SP.MOTION:] = camera[2]
                return torch.as_tensor(g, device=self.dev)
            place = geometry(np.ones((self.n, M.N)))
            expected, ask, told = self.expect(place)
            p, g, v = M.sample(m.denoiser, self.command, told, fix, self.cache, place[:, None], self.cfg, self.dice, place=ask)
            x = M.Percept(p, g, v, fix)
            place = geometry(m.distance(p)[:, 0].double().exp().cpu().numpy())
            chances = m.outcome.bin_logp(m.outcome.features(self.foreseen, m.belief.percept_embed(x, m.record.scan(p, self.one == 0, self.record)[1])))[:, 0].exp()
            reward = m.outcome.bin_value[torch.multinomial(chances, 1, generator=self.dice)[:, 0]]
            drawn = self.picture(p, v)
            self.take(x, reward, place, asked)
        return dict(drawn=drawn, expected=expected, chance=chances[:, m.outcome.bin_value > .5].sum(-1), paid=reward)
