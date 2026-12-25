"""Independent DEV qualification (same roots/tape, frozen probes) for optimizer seed 13519."""

import sys
from .base import C, OUT, np, save, torch
from .fit import SEEDS
from importlib import import_module
from saccade.predictive_eye import Trace
from types import MethodType

CPU, Data, F, GC, M, eye, make, time = C.CPU, C.Data, C.F, C.GC, C.M, C.eye, C.make, C.time
driver = import_module("artifacts.experiments.20261216_ap1_integration.release")
roots, step = driver.roots, driver.step


@torch.no_grad()
def run():
    start = time.monotonic()
    data = Data()
    m, cfg, c10 = make()
    slow = "--slow" in sys.argv
    eyes = {
        k: eye(m, c10, "candidate" if k == "candidate" else "published")
        for k in (("slow",) if slow else ("fixed", "new", "scale", "rescale", "published"))
    }
    for policy, E in eyes.items():
        if policy != "published":
            E.head.load_state_dict(
                torch.load(OUT / f"{policy}_{SEEDS[0]}.pt", map_location="cpu", weights_only=True)
            )
        E.policy = policy
        E.step = MethodType(step, E)
    den = m.denoiser
    tc = cfg["edm"]["shortcut"]["context_signal"]
    tau = tc / den.k_max
    code = M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)
    games = roots(data)
    worker = int(sys.argv[1])
    batches = range((worker % 2) * 8, len(games), 16)
    if worker >= 2:
        batches = list(batches)[::-1]
    for left in batches:
        if worker >= 2 and (left < 96 or (OUT / f"pilot{left - 32:03d}.npz").exists()):
            return
        if left >= 16:
            eyes.pop("published", None)
        name = ("slow" if slow else "pilot") + f"{left:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        rows = games[left : left + 8]
        n = len(rows)
        seed = 133700 + left
        d = data.gather([(i, t) for i, t, _ in rows], 65, seed)
        gen = torch.Generator().manual_seed(seed)
        tapes = torch.rand((2, n, 33), dtype=torch.float64, generator=gen)
        probe = torch.randint(49, (n,), generator=gen)
        p, v = m.perception.periphery(d["frames"])
        g = m.perception.sharp(M.crop(d["frames"][:, :32], d["fixation"][:, :32]).flatten(0, 1)).unflatten(
            0, (n, 32)
        )
        ri, rs = m.record.scan(p, d["first"], m.record.zero(n, CPU))
        emb = m.belief.percept_embed(M.Percept(p[:, :32], g, v[:, :32], d["fixation"][:, :32]), rs[:, :32])
        y, carry = m.belief(
            m.belief.tokens(emb, *(d[k][:, :32] for k in ("reward", "terminated", "action"))),
            m.belief.initial(n, CPU),
        )
        belief = torch.zeros(n, 33, y.shape[-1])
        belief[:, 32] = y[:, -1]
        pc, vc = M.context_noise((p, v), tau, gen)
        ng = (1 - tau) * torch.randn(n, 65, 9, 64, generator=gen)
        rw, stop = d["reward"][:, 33:], d["terminated"][:, 33:]
        record = dict(
            ep=np.array([e for e, _, _ in rows]),
            end=np.array([k for _, _, k in rows]),
            reward=rw.numpy(),
            death=stop.numpy(),
        )
        for tag, E in eyes.items():
            buf = []
            for tape in tapes:
                audit = Trace(63)
                choice, _ = E(d, 32, carry, belief, m.record.zero(n, CPU), tape, tc, seed, audit)
                choice = choice[:, :-1]
                bp = torch.stack(audit.beliefs, 1)
                h = m.outcome.features(bp[:, 1:], None)
                lp = m.outcome.reward_logp(h, rw)
                cl = F.logsigmoid(torch.where(stop, -1.0, 1.0) * m.outcome.cont_logit(h, rw))
                xy = E.centres[choice[:, -9:-1]]
                past = slice(55, 63)
                fine = m.perception.sharp(M.crop(d["frames"][:, past], xy).flatten(0, 1)).unflatten(0, (n, 8))
                cache = GC.prefix_cache(
                    den,
                    (pc[:, past], tau * fine + ng[:, past], vc[:, past]),
                    torch.full_like(d["prev_action"][:, past], code),
                    d["prev_action"][:, past],
                    (m.belief.memory(bp[:, -10:-2]), ri[:, past]),
                    xy,
                    None,
                    d["position"][:, past],
                )
                z = GC.scores(
                    m,
                    cfg,
                    M.Percept(p, ng, v, d["fixation"]),
                    d,
                    ri,
                    rs,
                    torch.arange(n),
                    torch.full((n,), 63),
                    choice[:, -1:],
                    probe,
                    seed,
                    (pc[:, 63:64], ng[:, 63:64], vc[:, 63:64]),
                    (m.belief.memory(bp[:, -2:-1]), ri[:, 63:64]),
                    cache,
                    audit.carry,
                )[:, 0]
                torch.testing.assert_close(z[:, 0], (lp + cl)[:, -1], rtol=0.0001, atol=0.0001)
                buf.append(
                    dict(choice=choice.numpy(), reward=lp.numpy(), cont=cl.numpy(), visual=z[:, 1].numpy())
                )
            for k in buf[0]:
                record[tag + "_" + k] = np.stack([z[k] for z in buf], 1)
        base = np.load(C.OUT / f"grade{left:03d}.npz")
        for key in base.files:
            if key in record:
                np.testing.assert_array_equal(base[key], record[key])
            else:
                record[key] = base[key]
        save(name, **record)

        print(left + n, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    run()
