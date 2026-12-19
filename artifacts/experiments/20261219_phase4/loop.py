"""Free later looks under shared randomness. A future Phase 3 checkpoint can supply exactly the same interface."""

from replay import (
    ROOT,
    RUN,
    E,
    M,
    MM,
    T,
    DEV,
    R,
    NS,
    torch,
    np,
    data,
    inputs,
    gen,
    SEED,
    gpu_check,
    encode,
)
from saccade import gaze_rollout as GR
from grade import estimates
import sys, json


def policy(m, eye, x, t, prior, seed):
    b = m.belief
    den = m.denoiser
    with T.autocast(DEV, m.cfg):
        record = R.records(x, m, gput(t)[None])[:, None]
        p, v = M.context_noise((x.p[t].float()[None, None], x.v[t].float()[None, None]), 0.875, gen(seed))
        code = torch.full((1, 1), M.shortcut_code(7, 2, 8), device=DEV)
        base = GR.physical_base(den, p, v, record, code, x.prev[t].expand(1, 1))
        base = tuple(z.expand(len(prior), *z.shape[1:]).contiguous() for z in base)
        spatial = den.time_angles(torch.zeros((), device=DEV), x.pos[t][None, None]).unsqueeze(-3)
        token = GR.current_tokens(
            den, base, b.memory(prior[:, None]), eye.rotary, (spatial.cos(), spatial.sin())
        )
        feat = GR.take_windows(token, eye.windows)
    return GR.probabilities(eye.head, feat, eye.mean, eye.std, eye.temperature, eye.mixture)


def gput(i):
    return torch.tensor(i, device=DEV, dtype=torch.long)


def free(m, eye, x, u, site):
    b = m.belief
    a = u.store
    seed = SEED + 1000 * x.world
    s = int(site["s"])
    # common prefix, including complete earlier lives. No target seen before making its prediction.
    assert x.z["life"][s] == x.z["life"][s + 8]
    carry = b.initial(1, DEV)
    with T.autocast(DEV, m.cfg):
        for sl in torch.arange(s, device=DEV).split(128):
            i, e = int(sl[0]), int(sl[-1]) + 1
            b.store = NS(
                key_in=a.key_in[:, :e],
                val_in=a.val_in[:, :e],
                mask=a.mask[:, i:e, :e],
                earlier=a.earlier[:, i:e, :e],
                force=None,
            )
            y, carry = b(
                u.tokens[:, 2 * i : 2 * e], carry, u.first[i:e].long().cumsum(0)[None].repeat_interleave(2, 1)
            )
        b.store = None
        prior = y[:, -1].float()
    # Two free arms, their fixed subsequent gaze counterparts, and a duplicate.
    n = 5
    carry = M.carry_rows(carry, torch.zeros(n, dtype=torch.long, device=DEV))
    prior = prior.expand(n, -1).contiguous()
    k = a.key_in[:, : s + 9].repeat(n, 1, 1)
    v = a.val_in[:, : s + 9].repeat(n, 1, 1)
    logs = []
    for step in range(9):
        t = s + step
        probs = policy(m, eye, x, t, prior, seed + step)
        uniform = torch.rand((), generator=gen(seed + 200 + step), device=DEV, dtype=torch.float64)
        look = (probs.double().cumsum(-1) < uniform).sum(-1).clamp(max=48)
        if not step:
            look = gput([int(site[k]) for k in ("i", "b", "i", "b", "i")])
        else:
            look[2:4] = (x.fix[t, 0] - 1) * 7 + x.fix[t, 1] - 1
        assert torch.equal(prior[0], prior[4]) and torch.equal(probs[0], probs[4])
        with T.autocast(DEV, m.cfg):
            y = m.outcome.features(prior, None)
            rr = u.reward[t].expand(n)
            reward = m.outcome.reward_logp(y, rr)
            cont = m.outcome.cont_logit(y, rr).float()
            joint = reward + torch.nn.functional.logsigmoid(torch.where(u.done[t], -cont, cont))
            logs.append((probs, look, joint, prior))
            if step == 8:
                break
            fix = eye.centres[look]
            sharp = m.perception.sharp(M.crop(x.rgb[t].expand(n, -1, -1, -1), fix)).float()
            sensory = MM.sensory(
                b, M.Percept(x.p[t].float().expand(n, -1, -1), sharp, x.v[t].float().expand(n, -1), fix)
            )
            for offset in (0, 1):
                k[:, t - offset, 256 * offset : 256 * (offset + 1)] = sensory
                start = MM.OBS * offset + 81 * 16
                v[:, t - offset, start : start + 625] = torch.cat(
                    [sharp.flatten(1), torch.nn.functional.one_hot(look, 49)], -1
                )
            z = b.tokens(
                (sensory + u.rec[t])[:, None], rr[:, None], u.done[t].expand(n, 1), u.act[t].expand(n, 1)
            )
            b.store = NS(
                key_in=k[:, :t],
                val_in=v[:, :t],
                mask=a.mask[:, t : t + 1, :t].expand(n, -1, -1),
                earlier=a.earlier[:, t : t + 1, :t].expand(n, -1, -1),
                force=None,
            )
            y, carry = b(z, carry, backend="contiguous")
            prior = y[:, 1].float()
            b.store = None
    probs, look, joint, y = (torch.stack(a) for a in zip(*logs))
    assert torch.equal(y[1, :2], y[1, 2:4])
    return probs, look, joint, y


def summarize():
    z = dict(np.load(ROOT / "loop.npz"))
    w = z["w"]
    out = {}
    for name in ["feedback", "control"]:
        p = z[name]
        data = {}
        if name == "control":
            for j, key in enumerate(["denied", "no_previous_lives", "zero_belief"], 1):
                data[key + "_tv"] = abs(p[:, 0] - p[:, j]).sum(-1) / 2
                data[key + "_top"] = p[:, 0].argmax(-1) != p[:, j].argmax(-1)
        else:
            a = z["look"]
            j = z["joint"]
            data["any_switch"] = (a[:, 1:, 0] != a[:, 1:, 1]).any(1)
            for key, index in [("free", 0), ("fixed", 2)]:
                d = abs(p[:, 1:, index] - p[:, 1:, index + 1]).sum(-1) / 2
                data[key + "_tv"] = d.mean(-1)
                data[key + "_first"] = d[:, 0]
                data[key + "_last"] = d[:, -1]
                data[key + "_joint_delta"] = (j[:, 1:, index] - j[:, 1:, index + 1]).mean(-1)
                data[key + "_top"] = (p[:, 1:, index].argmax(-1) != p[:, 1:, index + 1].argmax(-1)).mean(1)
        out[name] = estimates(w, data)
    (ROOT / "loop.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


@torch.no_grad()
def main():
    gpu_check()
    torch.cuda.set_per_process_memory_fraction(0.45)
    ck = torch.load(encode.CK, map_location="cpu", weights_only=False, mmap=True)
    m = E.models(E.OUT / "final_1800.pt")[0]
    eye = encode.EV.Evaluation(ck, RUN / "unused", True, DEV).rollout(m)
    sites = np.load(ROOT / "sites.npz")["sites"]
    pairs = []
    for row in sites[sites["tag"] == "32"]:
        w = int(row["w"])
        if w % 5 == 0:
            gpu_check()
        path = RUN / f"loop{w}.npz"
        if not path.exists() or "--smoke" in sys.argv:
            x = data(w, m)
            u = inputs(x, m)
            p, a, j, y = free(m, eye, x, u, row)

            def no_past(st, t):
                st.mask &= ~st.earlier.bool()

            bh = [
                E.beliefs(m, x, u.e, read=use, edit=edit)[0]
                for use, edit in [(True, None), (False, None), (True, no_past)]
            ]
            when = sites[(sites["tag"] == "later") & (sites["w"] == w)]
            t = int(when[0]["t"]) if len(when) else int(row["s"])
            feat = torch.stack([q[t] for q in bh] + [torch.zeros_like(bh[0][t])])
            cp = policy(m, eye, x, t, feat, SEED + w)
            if "--smoke" in sys.argv:
                print("look", a.T, "probs", cp.max(1), "joint", j[:2], flush=True)
                break
            np.savez(
                path,
                w=w,
                t=t,
                cross=len(when) > 0,
                feedback=p.cpu().numpy(),
                look=a.cpu().numpy(),
                joint=j.cpu().numpy(),
                control=cp.cpu().numpy(),
            )
        pairs.append(dict(np.load(path)))
        if w % 10 == 0:
            print(w, flush=True)
    if pairs:
        np.savez_compressed(ROOT / "loop.npz", **{k: np.stack([f[k] for f in pairs]) for k in pairs[0]})
        summarize()


if __name__ == "__main__":
    main()
