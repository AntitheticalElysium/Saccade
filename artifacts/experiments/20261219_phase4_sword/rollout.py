"""Self-fed AP1 rollouts from the complete real prefix, without the Phase 3 replacement reader."""

from pilot import torch, M, T, CK, np, ROOT, RUN, DEV, load, configure, gpu_check
from saccade.eval import s1 as S, ap1 as AP
import time, sys, gc
from torch import nn
from torch.nn import functional as F

N = 16


def gen(seed):
    return torch.Generator(device=DEV).manual_seed(int(seed))


def drawprob(lp, u):
    return (u[..., None] > lp.exp().double().cumsum(-1)).sum(-1).clamp_max(lp.shape[-1] - 1)


class Motion(nn.Module):
    # Same AP1-era movement adapter as the full-history dream tests.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1321, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 15)
        )
        self.register_buffer("protos", torch.zeros(5, 2))
        self.load_state_dict(
            torch.load(
                ROOT.parent / "20261216_ap1_integration/run/adapt.pt", map_location="cpu", weights_only=True
            )
        )

    def forward(self, p, v, a, rng):
        with torch.autocast("cuda", enabled=False):
            x = torch.cat((p.float().flatten(-2), v.float(), F.one_hot(a, 17).float()), -1)
            lp = self.net(x).unflatten(-1, (5, 3))[..., 0].log_softmax(-1)
            return self.protos[
                drawprob(lp, torch.rand(a.shape, generator=rng, dtype=torch.float64, device=DEV))
            ].long()


def creatures(r, p, v):
    x = torch.cat([p[..., :63, :].float(), v.float()[..., None, :].expand(*p.shape[:-2], 63, 8)], -1)
    with torch.autocast("cuda", enabled=False):
        return r(x.flatten(0, -2))["kind"].argmax(1).view(*p.shape[:-2], 63)


def input_rows(d, start, n):
    return {
        k: torch.tensor(v[start : start + n], device=DEV) for k, v in d.items() if k not in ("ids", "exogenous")
    }


def step(m, carry, record, cache, bank, x, frame, a0, action, reward, done, fix, pos, rng, shared=False):
    m0 = m.belief.memory(frame), record
    prepared = None
    if shared:
        half = M.context_noise(tuple(z[: len(a0) // 2] for z in x), 0.875, rng)
        prepared = tuple(torch.cat([z, z], 0) for z in half)
    cache = M.context_pass(
        m.denoiser, x, a0, m0, fix, cache, m.cfg, rng, place=bank, prepared=prepared, pos=pos
    )
    record = m.record.scan(x[0], torch.zeros_like(a0, dtype=torch.bool), record[:, 0])[1]
    emb = m.belief.percept_embed(M.Percept(*x, fix), record)
    y, carry = m.belief(m.belief.tokens(emb, reward, done, action), carry, backend="contiguous")
    return carry, record, cache, y[:, 1:2]


@torch.no_grad()
def generate(m, eye, h, reader, inputs, seed, horizon=32):
    n = len(inputs["frames"])
    b = 2 * n
    den = m.denoiser
    cache = den.new_cache()
    bank = M.PlaceStream(den.place, b, DEV)
    carry = m.belief.initial(b, DEV)
    record = m.record.zero(b, DEV)[:, None]
    pred = torch.zeros(b, 1, 256, device=DEV)

    def twice(q):
        return torch.cat([q, q], 0)

    def item(name, i):
        return twice(inputs[name][:, i : i + 1])

    uid = item("episode", 0)

    def tick(i):
        return torch.full_like(uid, i)

    outs = []
    with T.autocast(DEV, m.cfg):
        ob = m.perception(inputs["frames"], inputs["fixation"])
        for t in range(32):
            pos, fix = item("position", t), item("fixation", t)
            bank.read(pos, tick(t), uid, fix)
            x = tuple(twice(z[:, t : t + 1]).float() for z in ob.parts())
            carry, record, cache, pred = step(
                m,
                carry,
                record,
                cache,
                bank,
                x,
                pred,
                item("prev_action", t),
                item("action", t),
                item("reward", t),
                item("terminated", t),
                fix,
                pos,
                gen(seed + t),
                True,
            )
        assert torch.equal(pred[:n], pred[n:]) and torch.equal(bank.W[:n], bank.W[n:])
        for kv in cache["kv"]:
            for z in kv:
                assert torch.equal(z[:n], z[n:])
        truth = ob.p[:, 32 : 32 + horizon].float()
        actual = creatures(reader, truth, ob.v[:, 32 : 32 + horizon])
        for k in range(horizon):
            t = 32 + k
            a0 = item("prev_action", t)
            key = seed + 100 + 7 * k
            pos = pos + h(x[0], x[2], a0, gen(key))
            fix = torch.ones(b, 1, 2, dtype=torch.long, device=DEV)
            bank.read(pos, tick(t), uid, fix)
            mem = m.belief.memory(pred), record
            out = m.outcome
            f = out.features(pred, None)
            rng = gen(key + 1)
            lp = out.bin_logp(f)
            rr = out.bin_value[
                drawprob(lp, torch.rand(a0.shape, generator=rng, device=DEV, dtype=torch.float64))
            ]
            dead = torch.rand(a0.shape, generator=rng, device=DEV) > out.cont_logit(f, rr).float().sigmoid()

            def choose(p, v):
                g = gen(key + 2)
                pc, vc = M.context_noise((p, v), 0.875, g)
                return AP.sample_fixation(
                    eye,
                    pc,
                    vc,
                    a0,
                    mem,
                    torch.rand(a0.shape, generator=g, device=DEV, dtype=torch.float64),
                    pos,
                )

            x, fix = M.sample(
                den,
                [(81, 16), (9, 64), (8,)],
                a0,
                mem,
                fix,
                cache,
                m.cfg,
                gen(key + 3),
                choose=choose,
                place=bank,
                pos=pos,
            )
            outs.append((x[0][:, 0], x[2][:, 0], pos[:, 0], rr[:, 0], dead[:, 0], fix[:, 0]))
            carry, record, cache, pred = step(
                m, carry, record, cache, bank, x, pred, a0, item("action", t), rr, dead, fix, pos, gen(key + 4)
            )
        p, v, loc, reward, death, fix = (torch.stack(q, 1) for q in zip(*outs))
        species = creatures(reader, p, v)

    def draws(z):
        return z.view(2, n, *z.shape[1:]).transpose(0, 1)

    # Continue tensor computation even for inactive streams. All summaries use absorbing endpoints.
    end = draws(death).int().cumsum(-1) > 0
    realend = inputs["terminated"][:, 32 : 32 + horizon].int().cumsum(-1) > 0
    alive = ~F.pad(end[:, :, :-1], (1, 0))
    realalive = ~F.pad(realend[:, :-1], (1, 0))
    keep = alive & realalive[:, None]
    predp = draws(p).float()
    realp = truth[:, None]
    dist = lambda z: z.square().mean((-2, -1))
    # Kill the visual stream after the terminal percept. An explicit end indicator gets one block of weight.
    zp = predp * alive[..., None, None]
    zt = realp * realalive[:, None, :, None, None]
    err = dist(zp - zt) + (end != realend[:, None]).float()
    spread = dist(zp - zp.flip(1)) + (end != end.flip(1)).float()
    pos_true = inputs["position"][:, 32 : 32 + horizon]
    starts = inputs["position"][:, 31:32]
    diff = draws(loc) - pos_true[:, None]
    result = dict(
        err=err,
        spread=spread,
        valid=keep,
        visual=dist(predp - realp),
        pair=dist(predp - predp.flip(1)),
        move_error=diff.abs().sum(-1),
        steps=draws(loc) - torch.cat([starts[:, None].expand(-1, 2, -1, -1), draws(loc)[:, :, :-1]], 2),
        reward=draws(reward) * alive,
        real_reward=inputs["reward"][:, 32 : 32 + horizon],
        end=end,
        realend=realend,
        alive=alive,
        realalive=realalive,
        species=draws(species).byte(),
        actual=actual.byte(),
        looks=draws(fix).byte(),
    )
    assert all(z.isfinite().all() for z in result.values())
    return {k: v.cpu().numpy() for k, v in result.items()}


def run(name, smoke):
    configure()
    m, cfg, ck = load(None if name == "start" else name)
    e = AP.Evaluation(ck, RUN / "unused", True, DEV)
    assert e.version == 3521
    eye = e.rollout(m)
    reader = S.load_reader(CK.parent / "s1/results.reader.pt", CK, DEV)
    motion = Motion().eval().to(DEV).requires_grad_(False)
    d = dict(np.load(RUN / "panel.npz"))
    rows = []
    tic = time.monotonic()
    for i in range(0, len(d["ids"]), N):
        if i % (4 * N) == 0:
            gpu_check()
        path = RUN / f"{name}_roll{i}.npz"
        if not path.exists() or smoke:
            c = input_rows(d, i, N)
            r = generate(m, eye, motion, reader, c, 612031 + i * 500, 3 if smoke else 32)
            if smoke:
                print(r["visual"].mean((0, 1)), r["looks"].min(), r["looks"].max())
                break
            np.savez(path, **r)
        rows.append(dict(np.load(path)))
        print(
            name,
            i,
            round(time.monotonic() - tic, 2),
            int(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
    if rows:
        np.savez_compressed(
            ROOT / f"roll_{name}.npz",
            ids=d["ids"],
            exo=d["exogenous"],
            **{k: np.concatenate([z[k] for z in rows]) for k in rows[0]},
        )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name if name != "smoke" else "start", name == "smoke")
        gc.collect()
        torch.cuda.empty_cache()
