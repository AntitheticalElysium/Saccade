"""Closed loop from simulator resets. The fixation decision is the only treatment."""

from .core import (
    load,
    D,
    M,
    C,
    GR,
    np,
    torch,
    mod,
    LAST,
    se,
    guard,
    cat,
    save,
    log,
    write,
    time,
    sys,
    DEV,
    rng,
    SEEDS,
    R,
    coeff,
    exists,
    RUN,
)
from . import look, acquire
import jax
import jax.numpy as jnp

P = mod(LAST + "play")
ROLES = ["uniform", "published", "current", "temporal", "integrated", "act_integrated"]
SIZE = 8
H = 256


def assemble(name):
    out = []
    for s in SEEDS:
        a = torch.load(look.path(name, s), map_location="cpu", weights_only=True)
        model = look.net_for(name)
        model.load_state_dict(a["head"])
        out.append((model.eval().to(DEV), a["avg"].to(DEV), a["std"].to(DEV)))
    return out


def gaze(bank, x, motor):
    f = GR.take_windows(x.half().float(), C.WIN.to(DEV)).half().float()
    probs = []
    for net, mu, sd in bank:
        z = net((f - mu) / sd)
        v = (z[:, :, :2].mean(2) + z[:, :, 2]) if motor else z.sum(2)
        probs.append((v / 0.125).softmax(1))
    return torch.stack(probs).mean(0)


class Game(P.Trial):
    def __init__(self, model, eye, policies, n, roles):
        self.roles = roles
        self.lanes = n
        self.pol = policies
        super().__init__(model, eye, n * len(roles), "store")

    def same(self, x):
        return x.repeat(len(self.roles), *([1] * (x.ndim - 1)))

    def acquire_one(self, frame, reward, dead, movement, t, initial, seed, smoke):
        b = self.model.belief
        den = self.model.denoiser
        self.pos = self.pos + movement[:, None]
        p, v = self.model.perception.periphery(frame[:, None])
        prev = self.past[:, -1:]
        mem = (b.memory(self.pred), self.record[:, None])
        f0 = torch.ones_like(self.pos)
        self.bank.read(self.pos, torch.full_like(self.uid, t), self.uid, f0)
        g = rng(seed)
        rate = self.eye.context / den.k_max

        def corrupt(v):
            return v * rate + (1 - rate) * self.same(
                torch.randn(v[: self.lanes].shape, device=DEV, generator=g)
            )

        pc, vc = corrupt(p), corrupt(v)
        if t == 0:
            fix = self.same(initial)[:, None]
        else:
            code = torch.full_like(
                prev, M.shortcut_code(self.eye.context, den.k_max.bit_length() - 1, den.k_max)
            )
            ang = den.time_angles(self.pos.new_zeros((), dtype=torch.float), self.pos).unsqueeze(-3)
            base = GR.physical_base(den, pc, vc, mem[1], code, prev)
            now = GR.current_tokens(den, base, mem[0], self.eye.rotary, (ang.cos(), ang.sin()))
            z = (pc, pc.new_zeros(self.n, 1, 9, den.inp[1].in_features), vc)
            # Keep all histories intact. Neutralize only the current read on the temporal lanes.
            phase = den.place.location.phase(self.pos)
            active = torch.tensor([r != "temporal" for r in self.roles], device=DEV).repeat_interleave(
                self.lanes
            )[:, None, None, None]
            table = {}
            for j, store in enumerate(den.place.stores):
                null = den.place.tokens(den.place.feature(j, phase) @ store.W2_0.T, f0)
                table[j] = torch.where(active, self.bank.reads[j], null)
            h = acquire.phys(
                den, z, code, prev, mem, self.cache, M.PlaceReads(den.place, table), self.pos, f0
            )[:, -1]
            u = self.same(torch.rand((self.lanes, 1), device=DEV, dtype=torch.float64, generator=g))
            prob = []
            for j, name in enumerate(self.roles):
                ix = slice(j * self.lanes, (j + 1) * self.lanes)
                if name == "uniform":
                    x = pc.new_full((self.lanes, 49), 1 / 49)
                elif name == "published":
                    eye = self.eye
                    x = GR.probabilities(
                        eye.head,
                        GR.take_windows(now[ix], eye.windows),
                        eye.mean,
                        eye.std,
                        eye.temperature,
                        1.0,
                    )
                else:
                    x = gaze(
                        self.pol[name], now[ix] if name == "current" else h[ix], name == "act_integrated"
                    )
                prob.append(x)
            qq = torch.cat(prob)
            assert torch.isfinite(qq).all()
            fix = self.eye.centres[torch.searchsorted(qq.double().cumsum(1), u).clamp_max(48)]
            if smoke and t <= 12:
                candidate = P.sample_fixation(self.eye, pc, vc, prev, mem, u, self.pos)
                ix = slice(self.lanes, 2 * self.lanes)
                torch.testing.assert_close(candidate[ix], fix[ix])
        sharp = self.model.perception.sharp(M.crop(frame[:, None], fix).flatten(0, 1))[:, None]
        obs = M.Percept(p, sharp, v, fix)
        gs = corrupt(sharp)
        self.cache = M.context_pass(
            den,
            obs.parts(),
            prev,
            mem,
            fix,
            self.cache,
            self.model.cfg,
            None,
            place=self.bank,
            pos=self.pos,
            prepared=(pc, gs, vc),
        )
        rec = self.model.record.scan(p, torch.zeros_like(prev, dtype=torch.bool), self.record)[1]
        self.record = rec[:, 0]
        self.token = b.tokens(b.percept_embed(obs, rec), reward[:, None], dead[:, None], prev.clamp_min(0))[
            :, :1
        ]
        h0 = b(self.token, self.carry)[0][:, 0]
        return dict(
            t=torch.full((self.n,), t, device=DEV),
            p=p[:, 0].half(),
            v=v[:, 0].half(),
            g=sharp[:, 0].half(),
            b=h0.half(),
            fix=fix[:, 0].half(),
            rec=b.record_in[0](self.record).half(),
            past=self.past,
        )


class Pair(Game):
    """The prior record, movement and Mamba are identical. Neither eye here reads the denoising cache."""

    def acquire_one(self, frame, reward, dead, movement, t, initial, seed, smoke):
        b = self.model.belief
        self.pos = self.pos + movement[:, None]
        p, v = self.model.perception.periphery(frame[:, None])
        prev = self.past[:, -1:]
        if t == 0:
            fix = self.same(initial)[:, None]
        else:
            g = rng(seed)
            rate = self.eye.context / self.model.denoiser.k_max

            def noise(x):
                return x * rate + (1 - rate) * self.same(
                    torch.randn(x[: self.lanes].shape, device=DEV, generator=g)
                )

            pc, vc = noise(p), noise(v)
            u = self.same(torch.rand((self.lanes, 1), device=DEV, dtype=torch.float64, generator=g))
            fix = P.sample_fixation(
                self.eye, pc, vc, prev, (b.memory(self.pred), self.record[:, None]), u, self.pos
            )
            flat = pc.new_full((self.lanes, 49), 1 / 49)
            random = self.eye.centres[
                torch.searchsorted(flat.double().cumsum(1), u[: self.lanes]).clamp_max(48)
            ]
            fix[: self.lanes] = random
        sharp = self.model.perception.sharp(M.crop(frame[:, None], fix).flatten(0, 1))[:, None]
        ob = M.Percept(p, sharp, v, fix)
        rec = self.model.record.scan(p, torch.zeros_like(prev, dtype=torch.bool), self.record)[1]
        self.record = rec[:, 0]
        self.token = b.tokens(b.percept_embed(ob, rec), reward[:, None], dead[:, None], prev.clamp_min(0))[
            :, :1
        ]
        h0 = b(self.token, self.carry)[0][:, 0]
        return dict(
            t=torch.full((self.n,), t, device=DEV),
            p=p[:, 0].half(),
            v=v[:, 0].half(),
            g=sharp[:, 0].half(),
            b=h0.half(),
            fix=fix[:, 0].half(),
            rec=b.record_in[0](self.record).half(),
            past=self.past,
        )


def independent():
    x = cat([dict(np.load(f)) for f in sorted(RUN.glob("confirmation_????.npz"))])
    ep = x["ep"]
    np.testing.assert_array_equal(ep, np.random.default_rng(192047).permutation(1009)[320:])
    assert not np.intersect1d(ep, load("lives")["ep"]).size
    out = {}
    archive = {"ep": ep}
    for k in ("cmd", "r", "fix", "end", "ach"):
        assert (x[k][:, :, 0] == x[k][:, 0:1, 0]).all()
    for i, k in enumerate(ROLES[:2]):
        end = x["end"][:, i]
        alive = (end.cumsum(1) - end) == 0
        y = x["r"][:, i].astype(float) * alive
        count = alive.sum(1)
        data = dict(
            return256=y.sum(1),
            discounted=(y * 0.997 ** np.arange(H)).sum(1),
            survival=~end.any(1),
            steps=count,
            achievements=x["ach"][:, i][np.arange(len(ep)), count - 1].sum(1),
        )
        archive.update({k + "_" + name: z for name, z in data.items()})
    initial = load("lives")
    for key in data:
        a, b = [archive[k + "_" + key] for k in ROLES[1::-1]]
        out[key] = se(ep, a, reference=b)
        if key != "discounted":
            both = np.r_[initial["ep"], ep]
            out["pooled_" + key] = se(
                both, np.r_[initial["published_" + key], a], reference=np.r_[initial["uniform_" + key], b]
            )
        log(key, out[key])
    save("replication", **archive)
    write("replication", out)


def report():
    d = cat([dict(np.load(p)) for p in sorted(RUN.glob("live_????.npz"))])
    ep = d["ep"]
    assert len(ep) == len(set(ep.tolist())) == 320
    table = {}
    for i, r in enumerate(ROLES):
        end = d["end"][:, i]
        alive = (np.cumsum(end, 1) - end) == 0
        y = d["r"][:, i] * alive
        fixation = d["fix"][:, i]
        row = {f"return{k}": y[:, :k].sum(1) for k in (32, 64, 128, H)}
        row.update(
            survival=~end.any(1),
            steps=alive.sum(1),
            achievements=d["ach"][:, i][np.arange(len(ep)), alive.sum(1) - 1].sum(1),
            hud=(((fixation[:, :, 0] >= 6) & alive).sum(1) / alive.sum(1)),
            repeat=((fixation[:, 1:] == fixation[:, :-1]).all(2) & alive[:, 1:]).sum(1)
            / np.maximum(alive.sum(1) - 1, 1),
        )
        table[r] = row
    panels = {}
    for a, b in [("integrated", "temporal"), ("integrated", "current"), ("act_integrated", "integrated")] + [
        (a, b) for b in ["uniform", "published"] for a in ROLES[1:] if a != b
    ]:
        name = f"{a}_vs_{b}"
        panels[name] = {k: se(ep, v, reference=table[b][k]) for k, v in table[a].items()}
        log(name, panels[name]["return256"])
    save("lives", ep=ep, **{name + "_" + k: x for name, dct in table.items() for k, x in dct.items()})
    write("live", panels)


@torch.no_grad()
def run(smoke, confirm=False):
    torch.cuda.set_per_process_memory_fraction(0.27 if smoke else 0.43)
    m, eye, eps = P.world()
    R.install(m, coeff()).requires_grad_(False)
    assert eye.mixture == 1.0
    actors = [P.rebuild("sight:goal", s, DEV) for s in P.SEEDS]
    copies = ROLES + ["integrated"] if smoke else ROLES
    init, tick = P.sim()
    policies = {name: assemble(name) for name in ROLES[2:]}
    N = SIZE
    order = np.random.default_rng(192047).permutation(len(eps))[:320]
    tic = time.monotonic()
    if confirm:
        copies = ROLES[:2]
        order = np.random.default_rng(192047).permutation(len(eps))[320:]
        N = 24
    for lo in [None] + list(range(0, len(order), N)) if confirm else range(0, len(order), N):
        check_only = lo is None
        if check_only:
            lo = 0
            copies = ROLES
            N = SIZE
        elif confirm:
            lo += 320
            copies = ROLES[:2]
            N = 24
        name = f"confirmation_{lo:04d}" if confirm else f"live_{lo:04d}"
        if not smoke and not check_only and exists(name):
            continue
        guard()
        if check_only:
            games = load("live_0000")["ep"]
        elif confirm:
            games = order[lo - 320 : lo - 320 + N]
        else:
            games = order[lo : lo + N]
        true = len(games)
        games = np.resize(games, N)
        t0 = time.monotonic()
        trial = (Pair if confirm else Game)(m, eye, policies, N, copies)
        keys = jnp.stack([D.RP._slot_keys(eps[i].shard, eps[i].slot)[0] for i in games])
        state, img = init(jnp.tile(keys, (len(copies), 1)))
        for j, e in enumerate(games):
            np.testing.assert_allclose(img[j], D.frames_of(eps[e], 0, 0)[0], rtol=0, atol=1)
        first = torch.as_tensor(D.fixation_prior(np.random.default_rng(590178 + lo), (N,)), device=DEV)
        rnd = jax.random.split(jax.random.PRNGKey(685012 + lo), H * N).reshape(H, N, 2)
        noise = -torch.empty(H, N, 17, device=DEV).exponential_(generator=rng(210372 + lo)).log()
        x = torch.tensor(np.asarray(img), device=DEV)
        reward = torch.zeros(trial.n, device=DEV)
        dead = reward.bool()
        step = torch.zeros((trial.n, 2), device=DEV, dtype=torch.long)
        res = []
        for t in range(24 if smoke else H):
            d = trial.acquire_one(x, reward, dead, step, t, first, 8001315 + H * lo + t, smoke)
            pi = P.mean(actors, d, "full")
            cmd = (pi.log() + trial.same(noise[t])).argmax(1)
            assert torch.isfinite(pi).all()
            if t == 0:
                assert (cmd.reshape(-1, N) == cmd[:N]).all()
            trial.issue(cmd)
            state, img, r, end, dy, ach = tick(
                jnp.tile(rnd[t], (len(copies), 1)), state, jnp.asarray(cmd.cpu().numpy(), jnp.int32)
            )
            x, reward, dead, step = [torch.as_tensor(np.array(y), device=DEV) for y in (img, r, end, dy)]
            res.append(
                [
                    np.asarray(y).reshape(len(copies), N, *y.shape[1:]).swapaxes(0, 1)
                    for y in [cmd.cpu().numpy(), d["fix"].cpu().numpy().astype("i1"), r, end, ach]
                ]
            )
        out = {k: np.stack(v, 2) for k, v in zip(["cmd", "fix", "r", "end", "ach"], zip(*res))}
        log(
            lo,
            round(time.monotonic() - t0, 2),
            round(time.monotonic() - tic, 1),
            torch.cuda.max_memory_allocated() / 2**30,
        )
        if smoke:
            for k, x in out.items():
                np.testing.assert_array_equal(x[:, 4], x[:, -1])
            log("repeat and published controls passed")
            return
        if check_only:
            ref = load("live_0000")
            for k, v in out.items():
                np.testing.assert_array_equal(v[:, :2], ref[k][:, :2])
            log("two-policy first group matches every transition")
            continue
        save(name, ep=games[:true], **{k: x[:true] for k, x in out.items()})
    if confirm:
        independent()
    else:
        report()


if __name__ == "__main__":
    if "--confirm" in sys.argv:
        run(False, True)
    elif "--report" in sys.argv:
        report()
    else:
        run("--test" in sys.argv)
