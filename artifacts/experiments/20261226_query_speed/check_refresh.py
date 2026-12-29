"""Admission, recurrence, intervention, future independence and gradients for a 256-step learner."""

from base import M, TR, DIR, WORLD, MAZE, torch, BASE
import json, sys
from refresh import Interval
from variants import install
from check_local import rel


def truth(m, pc, t, P, x, fresh, step, unrelated):
    batch = pc.p.shape[0]
    pm = m.denoiser.place
    b = m.belief
    mind = b.recollection
    st = pm.store(batch, pc.p.shape[1] + P, x.device, blank=P)
    outputs = []
    past = []
    carry = b.initial(batch, x.device)
    for i in range(0, pc.p.size(1), step):
        a = i + P
        l = slice(i, i + step)
        atr = slice(a, a + step)
        if i:
            with torch.no_grad():
                pm.settle(st, t, a, m.outcome.surprise(outputs[-1][:, -1].detach(), t["reward"][:, a], t["terminated"][:, a]))
        mem = mind.past(st)
        past.append(mem)
        seq = t["first"][:, atr].long().cumsum(1).repeat_interleave(2, 1)
        y, carry = b(x[:, 2 * i : 2 * (i + step)], (*carry[:-1], mem), seq, fresh=fresh[:, l])
        outputs.append(y)
        with torch.no_grad():
            prev = torch.zeros_like(y[:, :1]) if not i else outputs[-2][:, -1:]
            pred = torch.cat([prev, y[:, 1:-1:2]], 1) * (~t["first"][:, atr, None])
            s = m.outcome.surprise(pred, t["reward"][:, atr], t["terminated"][:, atr])
            obs = M.Percept(pc.p[:, l], pc.g[:, l], pc.v[:, l], pc.fix[:, l])
            c = {k: z[:, i : i + P + step] for k, z in t.items()}
            pm.run(st, obs, c, P, y[:, ::2], s, reads=False)
            size = pm.fields.moments["broken"]
            st.codes[:, atr, -size:] = unrelated[:, l].to(st.codes.dtype)
            st.t += step
    return torch.cat(outputs, 1), past


def setup(cfg, dev):
    b, n, p = 2, 256, 8
    size = n + p
    t = dict(
        first=torch.zeros(b, size, device=dev, dtype=torch.bool),
        valid=torch.ones(b, size, dtype=torch.bool, device=dev),
        world=torch.ones(b, size, dtype=torch.long, device=dev),
        episode=torch.ones(b, size, dtype=torch.long, device=dev),
        ts=torch.arange(size, device=dev).expand(b, -1),
        reward=torch.randint(-1, 2, (b, size), device=dev).float(),
        terminated=torch.zeros(b, size, device=dev, dtype=torch.bool),
        prev_action=torch.randint(cfg["data"]["actions"], (b, size), device=dev),
    )
    # Lane 0 is continuous, to test the gradient. Lane 1 crosses two deaths
    # within the first world and a change of world, then another death.
    t["valid"][:, :p] = False
    t["world"][:, :p] = -1
    t["first"][:, p] = True
    t["first"][1, torch.tensor([30, 64, 102, 189, 192]) + p] = True
    t["terminated"][1, torch.tensor([30, 64, 102, 189, 192]) + p - 1] = True
    t["world"][1, 102 + p :] = 2
    t["prev_action"][t["first"]] = -1
    t["episode"] = t["first"].long().cumsum(1)
    if MAZE:
        t["felt"] = torch.randn(b, size, 6, device=dev)
        t["position"] = torch.randn(b, size, 342, device=dev)
    else:
        t["position"] = torch.randint(0, 10, (b, size, 2), device=dev)
    pc = M.Percept(
        torch.randn(b, n, 81, 16, device=dev),
        torch.randn(b, n, 9, 64, device=dev),
        torch.randn(b, n, 8, device=dev),
        torch.randint(1, 8, (b, n, 2), device=dev),
    )
    t["fixation"] = torch.nn.functional.pad(pc.fix, (0, 0, p, 0), value=4)
    seq = t["first"][:, p:].long().cumsum(1).repeat_interleave(2, 1)
    fresh = t["first"][:, p:] & (t["world"][:, p:] != t["world"][:, p - 1 : -1])
    x = (torch.randn(b, 2 * n, 256, device=dev) * 0.4).requires_grad_()
    return pc, t, p, seq, fresh, x


def check(m, cfg, dev):
    pc, t, p, seq, fresh, x = setup(cfg, dev)
    b = m.belief
    mind = b.recollection
    st = m.denoiser.place.store(len(x), p + 256, dev, blank=p)

    def empty(wide=False):
        return (*b.initial(len(x), dev)[:-1], mind.past(st, rows=st.world.shape[1] if wide else None))

    params = [x, *b.parameters(), *m.denoiser.place.fields.view.parameters()]
    objective = torch.randn(32, x.size(-1), device=dev)

    def grads(y):
        g = torch.autograd.grad((y[0, -32:].float() * objective).sum(), params, allow_unused=True)
        cat = lambda xs: torch.cat([z.detach().float().flatten() for z in xs if z is not None])
        return cat(g), g[0][:, :128].norm().item(), g[0][1].abs().max().item()

    def begin():
        return Interval(m, pc, t, p)

    trial = begin()
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        ref, banks = truth(m, pc, t, p, x, fresh, 64, trial.writer.codes["broken"])
        g0 = grads(ref)
        out, final = trial(x, empty(), seq, fresh)
        # The detached forecast pass uses the exact published memories.
        out2 = trial(x.detach(), empty(), seq, fresh)[0]
        g1 = grads(out)
        detached = begin()
        cut = detached(x, empty(), seq, fresh, True)[0]
        g2 = grads(cut)
        with torch.no_grad():
            first = {}
            for j, (a, z) in enumerate(zip(banks, trial.banks)):
                assert torch.equal(a.born, z.born), (j, a.born, z.born)
                assert torch.equal(a.now, z.now)
                ok = a.born >= 0
                first[j] = dict(
                    legal=ok.sum(1).tolist(),
                    key=rel(a.key[ok], z.key[ok]) if ok.any() else None,
                    values=rel(a.what[ok], z.what[ok]) if ok.any() else None,
                )
            mem = empty(True)
            sticky = []
            for l in range(0, 256, 64):
                tok = x[:, 2 * l : 2 * l + 128]
                seg = seq[:, 2 * l : 2 * l + 128] - (seq[:, 2 * l - 1 : 2 * l] if l else 0)
                y, mem = b(tok, mem, seg, fresh=fresh[:, l : l + 64])
                sticky.append(y)
                if l < 192:
                    trial.writer.append(l, y, mem[-1], inplace=True)
            # Perturb the future after step 175 while keeping the surrounding
            # distribution statistics, actions before that point, and noise fixed.
            newer = {k: z.clone() for k, z in t.items()}
            newer["reward"][:, p + 175 :] += 1
            newer["position"][:, p + 175 :] += 1
            nxt = x.detach().clone()
            nxt[:, 350:] += 1
            future = Interval(m, pc, newer, p)(nxt, empty(), seq, fresh)[0]
            without = b(x, empty(), seq, fresh=fresh)[0]
    stats = dict(
        answer=rel(ref.detach(), out.detach()),
        gradient=rel(g0[0], g1[0]),
        gradient_early=[g0[1], g1[1], g2[1]],
        other_lane=g1[2],
        shadow=rel(out.detach(), out2.detach()),
        held_eye=rel(out.detach(), torch.cat(sticky, 1)),
        detach=rel(out.detach(), cut.detach()),
        future=rel(out[:, :350].detach(), future[:, :350]),
        without=rel(out.detach(), without),
        admission=first,
    )
    print("boundaries", stats)
    assert first[1]["legal"] == [64, 64] and first[2]["legal"] == [128, 26] and first[3]["legal"] == [192, 90]
    assert g1[1] > 1.0e-10 and g2[1] == 0 and g1[2] == 0
    assert stats["shadow"]["rel"] < 1.0e-6 and stats["future"]["rel"] < 1.0e-6
    return stats


if __name__ == "__main__":
    device = torch.device("cuda" if sys.argv[1] == "gpu" else "cpu")
    if device.type == "cpu":
        sys.path.insert(0, str(DIR.parent / "20261223_writer_review"))
        from cpu import cpu
        import inspect

        scope = vars(__import__("cpu")).copy()
        expr = "(b + h)[:, :, None, :] - torch.diag_embed(h)"
        source = inspect.getsource(cpu)
        assert expr in source
        exec(source.replace(expr, "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), scope)
        M.FunctionalMamba3.forward = scope["cpu"]
    else:
        TR.pin_kernels()
    torch.manual_seed(26)
    ck = torch.load(BASE / "ckpt_02.pt", map_location="cpu", weights_only=False, mmap=True)
    model = M.M0(ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    with install("refresh"):
        out = check(model, ck["cfg"], device)
    (DIR / f"refresh_{WORLD}_{device.type}.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
