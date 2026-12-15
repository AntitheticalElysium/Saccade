"""One predicted displacement is broadcast before the first diffusion draw and retained through commit."""

import copy
from dataclasses import dataclass

import numpy as np
import torch

from saccade import chooser as C
from saccade import data as D
from saccade import gaze_rollout as GR
from saccade import model as M
from saccade import train as T

from .common import CAM, DREAM, ORIG, OUT, P, load_world
from .motion import draw, get_head


@dataclass
class State:
    bank: object
    cache: dict
    rec: torch.Tensor
    carry: object
    belief: torch.Tensor
    xy: torch.Tensor
    p: torch.Tensor
    v: torch.Tensor

    def fork(self):
        return State(
            self.bank.fork(),
            self.cache,
            self.rec.clone(),
            copy.deepcopy(self.carry),
            self.belief.clone(),
            self.xy.clone(),
            self.p.clone(),
            self.v.clone(),
        )


class World:
    def __init__(self, writer, seed, kind, slow=None):
        self.writer = writer
        self.seed = seed
        self.kind = kind
        self.cfg, self.m, _, self.cue = load_world(writer, seed, kind, slow)
        self.den = self.m.denoiser
        if kind == "visual":
            params = torch.load(
                OUT / f"calibrated_{slow or writer}_{seed}.pt", map_location="cuda", weights_only=True
            )
            self.cue.precision = params["precision"]
            self.cue.prior_strength = params["strength"]
        self.reader = P.fit(self.m, self.cfg, f"{slow or writer}_{seed}")
        self.motion = get_head().cuda().eval()
        self.motion.load_state_dict(
            torch.load(OUT / f"prior_{slow or writer}_{seed}.pt", weights_only=True, map_location="cuda")
        )
        eye = DREAM.load(ORIG / f"train_{slow or writer}_{seed}_96_16/eye.pt")
        head = GR.LookHead(2 * self.den.W).cuda().eval()
        head.load_state_dict(eye["candidate"])
        self.eye = GR.Rollout(
            self.m,
            head,
            eye["mean"].cuda(),
            eye["std"].cuda(),
            torch.tensor(eye["settings"]["temperature"], device="cuda"),
            torch.ones((), device="cuda"),
            1,
            True,
        )
        self.atoms = self.motion.protos.long().cpu().tolist()
        self.device = torch.device("cuda")
        self.shape = [
            (81, self.den.inp[0].in_features),
            (9, self.den.inp[1].in_features),
            (self.den.inp[2].in_features,),
        ]

    def prepare(self, step, p, valid=None, *, v=None, action=None, forecast=None):
        if self.cue is None:
            return
        self.cue.prepare(step, p, valid)
        if self.kind in ("centered", "visual"):
            with torch.autocast(p.device.type, enabled=False):
                lp = (
                    self.motion(p[:, 0].float(), v[:, 0].float(), action[:, 0])[0][:, None]
                    if forecast is None
                    else forecast
                )
                self.cue.expected_reference(p, lp.exp(), self.atoms, lp)

    def prefix(self, c, warm, seed, read_real=False):
        m = self.m
        B = len(c["frames"])
        dev = self.device
        bank = (M.PlaceStream if self.writer == "ridge" else DREAM.CodedStream)(self.den.place, B, dev)
        cache = self.den.new_cache()
        rec = m.record.zero(B, dev)
        carry = m.belief.initial(B, dev)
        pred = torch.zeros(B, 1, self.cfg["belief"]["width"], device=dev)
        gen = torch.Generator(device=dev)
        pp = pv = xy = None
        seen_classes = []
        with T.autocast(dev, self.cfg):
            for l in range(0, warm, 32):
                sl = slice(l, min(warm, l + 32))
                obs = m.perception(c["frames"][:, sl], c["fixation"][:, sl])
                if read_real:
                    with torch.autocast(dev.type, enabled=False):
                        logits = self.reader(obs.p.reshape(-1, 81, 16).float(), obs.v.reshape(-1, 8).float())
                        seen_classes.append(logits.argmax(-1).reshape(B, -1, 63).byte().cpu().numpy())
                before, after = m.record.scan(m.record.input(obs.p), c["first"][:, sl], rec)
                y, carry = m.belief(
                    m.belief.tokens(
                        m.belief.percept_embed(obs, after),
                        c["reward"][:, sl],
                        c["terminated"][:, sl],
                        c["action"][:, sl],
                    ),
                    carry,
                )
                cur = torch.cat((pred, y[:, 1::2]), 1)
                bm = m.belief.memory(cur[:, :-1])
                for j in range(obs.p.shape[1]):
                    t = l + j
                    s = slice(t, t + 1)
                    one = slice(j, j + 1)
                    pos = c["position"][:, s]
                    fix = obs.fix[:, one]
                    self.prepare(
                        torch.zeros_like(pos) if xy is None else pos - xy,
                        torch.zeros_like(obs.p[:, one]) if pp is None else pp,
                        torch.full_like(c["valid"][:, s], xy is not None) & ~c["first"][:, s],
                        v=obs.v[:, one] if pv is None else pv,
                        action=c["prev_action"][:, s],
                    )
                    bank.read(pos, c["ts"][:, s], c["episode"][:, s], fix)
                    cache = M.context_pass(
                        self.den,
                        tuple(z[:, one] for z in obs.parts()),
                        c["prev_action"][:, s],
                        (bm[:, one], before[:, one]),
                        fix,
                        cache,
                        self.cfg,
                        gen.manual_seed(seed + t),
                        place=bank,
                    )
                    pp, pv, xy = obs.p[:, one], obs.v[:, one], pos
                rec = after[:, -1]
                pred = cur[:, -1:]
        if read_real:
            self.last_observed_types = np.concatenate(seen_classes, 1)
        return State(bank, cache, rec, carry, pred, xy, pp, pv)

    def sampled_step(self, state, action, seed):
        u = torch.rand(
            len(action),
            device=self.device,
            dtype=torch.float64,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        )
        step, lp = draw(self.motion, state.p[:, 0], state.v[:, 0], action[:, 0], u, return_logp=True)
        self.pending_forecast = (state, action.data_ptr(), lp[:, None])
        return step[:, None]

    def generate(
        self, st, c, t, step, seed, *, scene=None, fixed=None, advance=True, quality=False, diagnostics=True
    ):
        m = self.m
        den = self.den
        dev = self.device
        gen = torch.Generator(device=dev)
        s = slice(t, t + 1)
        pre = c["prev_action"][:, s]
        xy = st.xy + step
        saved = getattr(self, "pending_forecast", None)
        self.pending_forecast = None
        lp = saved[2] if saved is not None and saved[0] is st and saved[1] == pre.data_ptr() else None
        self.prepare(step if scene is None else scene, st.p, v=st.v, action=pre, forecast=lp)
        rgen = torch.Generator(device=dev).manual_seed(seed + 37)
        lgen = torch.Generator(device=dev).manual_seed(seed + 781)
        with T.autocast(dev, self.cfg):
            fix = c["fixation"][:, s] if fixed is None else fixed[0]
            st.bank.read(xy, c["ts"][:, s], c["episode"][:, s], fix)
            memory = m.belief.memory(st.belief), st.rec[:, None]
            h = m.outcome.features(st.belief, None)
            reward = m.outcome.sample_reward(h, rgen)
            dead = torch.rand(reward.shape, device=dev, generator=rgen) > m.outcome.cont_logit(h, reward).sigmoid()
            if fixed is not None:
                reward, dead = fixed[1:]

            def choose(p, v):
                tc = self.cfg["edm"]["shortcut"]["context_signal"]
                pc, vc = M.context_noise((p, v), tc / den.k_max, lgen)
                code = torch.full_like(pre, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max))
                features = GR.current_tokens(
                    den, GR.physical_base(den, pc, vc, memory[1], code, pre), memory[0], self.eye.rotary
                )
                feat = GR.take_windows(features, C.WIN.to(dev))
                with torch.autocast("cuda", enabled=False):
                    probs = GR.probabilities(
                        self.eye.head, feat, self.eye.mean, self.eye.std, self.eye.temperature, self.eye.mixture
                    )
                    u = torch.rand((len(pre), 1), device=dev, dtype=torch.float64, generator=lgen)
                    return C.CENTRES.to(dev)[torch.searchsorted(probs.double().cumsum(-1), u).clamp_max(48)]

            result = M.sample(
                den,
                self.shape,
                pre,
                memory,
                fix,
                st.cache,
                self.cfg,
                gen.manual_seed(seed),
                choose=choose if fixed is None else None,
                place=st.bank,
            )
            parts, chosen = result if fixed is None else (result, fix)
            cells = torch.arange(63, device=dev).expand(len(pre), 1, -1)
            rgb = (
                m.pixels(m.tsp.predict(st.belief, parts[0], parts[2], cells), parts[2], cells)[0]
                if diagnostics
                else None
            )
            if quality:
                window = M.window(chosen)
                self.last_fine = m.pixels(m.tsp.reconstruct(parts[1], parts[2], window), parts[2], window)[0][
                    :, 0
                ].float()
            if advance:
                st.cache = M.context_pass(
                    den, parts, pre, memory, chosen, st.cache, self.cfg, gen.manual_seed(seed + 203), place=st.bank
                )
                _, after = m.record.scan(m.record.input(parts[0]), c["first"][:, s], st.rec)
                emb = m.belief.percept_embed(M.Percept(*parts, chosen), after)
                y, st.carry = m.belief(
                    m.belief.tokens(emb, reward, dead, c["action"][:, s]), st.carry, backend="contiguous"
                )
                st.belief = y[:, 1:2]
                st.rec = after[:, 0]
                st.xy = xy
                st.p, st.v = parts[0], parts[2]
            truth_r = c["reward"][:, s]
            rnll = -m.outcome.reward_logp(h, truth_r).float().reshape(-1) if diagnostics else None
        classes = self.reader(parts[0][:, 0].float(), parts[2][:, 0].float()) if diagnostics else None
        return (
            parts[0][:, 0].float(),
            classes,
            rgb[:, 0].float() if diagnostics else None,
            (chosen, reward, dead),
            rnll,
        )


def measured(prev, now, oldclass, newclass):
    t = CAM.shifts(prev, now)
    r = CAM.shifts(oldclass, newclass)
    tok = t.argmin(-1)
    cls = r.argmin(-1)
    a = np.sort(t, axis=-1)
    b = np.sort(r, axis=-1)
    valid = (tok == cls) & (a[..., 0] <= 0.8 * a[..., 1]) & (b[..., 0] <= 0.8 * b[..., 1])
    return tok, cls, valid


def gather(world, eps, starts, length, seed):
    n = len(starts)
    fixes = D.fixation_prior(np.random.default_rng(seed), (n, length))
    rows = [[(i, i + 1, int(starts[i]) + t, *fixes[i, t]) for t in range(length)] for i in range(n)]
    return T.tensors(D.gather(eps, rows, sensor=world.cfg["memory"]["sensor"]), world.device)
