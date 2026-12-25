"""Fixed downstream compatibility check. The historical action network is never trained."""

from prepare import R, P, DEV, I, torch, np, setup, guard, root
from importlib import import_module
from types import SimpleNamespace
import study as S
import assess
import json, time


def monitor(d, device):
    # First usable factual state of each group of twenty transitions selected without action or outcome conditioning.
    rng = np.random.default_rng(35221)
    return np.arange(0, 5000, 20)[None] + rng.integers(20, size=(96, 250))


@torch.no_grad()
def posterior(m, net, h, first, y, r, done, a, state, mode):
    c, prev = state
    token, msg, store = net(m, h, first, y, r, done, a, prev, mode)
    assert token == 0
    seq = first.long().cumsum(1).repeat_interleave(2, 1)
    x = torch.stack([h[:, :, 0] + msg, h[:, :, 1]], 2).flatten(1, 2)
    dest = []
    with S.T.autocast(DEV, m.cfg):
        for j in range(3, 6):
            z, st = m.belief.mixers[j](m.belief.norms[j](x), c[j - 3], seq)
            x = x + z
            dest.append(st)
        mixed = m.belief.final_norm(x)
    return mixed[:, ::2].float(), mixed[:, 1::2].float(), (dest, store)


@torch.no_grad()
def inputs(m, sel):
    out = []
    noise = []
    for g in range(37, 41):
        meta = dict(np.load(root(g) / f"meta{g}.npz"))
        obs = [np.load(root(g) / f"{g}_{n}.npy", mmap_mode="r") for n in ("p", "g", "v", "fix")]
        keep = meta["valid"] & ~meta["first"]
        chosen = sel[24 * (g - 37) : 24 * (g - 36)]
        t = np.where(keep)[1].reshape(24, -1)[np.arange(24)[:, None], chosen] - 1
        noise.extend(meta["eps"])
        for i in range(0, 24, 4):
            guard()
            s = slice(i, i + 4)
            times = t[s]
            at = np.arange(i, i + 4)[:, None], times
            v = {k: torch.tensor(a[at], device=DEV) for k, a in zip(("p", "g", "v", "fix"), obs)}
            src = times[:, :, None] + np.arange(-8, 0)
            lane = np.arange(i, i + 4)[:, None, None]
            older = (meta["life"][lane, src] == meta["life"][at][:, :, None]) & (src >= 0)
            v["past"] = torch.tensor(np.where(older, meta["act"][lane, src], -1), device=DEV)
            rec = m.record.zero(4, DEV)
            vals = [[] for _ in range(4)]
            for lo in range(0, int(times.max()) + 1, 128):
                rows = (s, slice(lo, lo + 128))
                p = torch.tensor(obs[0][rows], device=DEV).float()
                first = torch.tensor(meta["first"][rows], device=DEV)
                _, rs = m.record.scan(p, first, rec)
                rec = rs[:, -1].clone()
                for laneid in range(4):
                    ids = np.where((times[laneid] >= lo) & (times[laneid] < lo + 128))[0]
                    if len(ids):
                        vals[laneid].append(m.belief.record_in[0](rs[laneid, times[laneid, ids] - lo]))
            v["rec"] = torch.stack([torch.cat(vs, 0) for vs in vals])
            out.append({k: v.cpu().half() for k, v in v.items()})
            if i == 20:
                print("recorded", g, flush=True)
    return {k: torch.cat([u[k] for u in out]).flatten(0, 1).to(DEV) for k in out[0]}, np.asarray(noise)


@torch.no_grad()
def main():
    setup()
    m = I.model("control", DEV)
    d = S.dataset(m, 37, 41)
    sel = monitor(d, DEV)
    data, noise = inputs(m, sel)
    old = import_module("artifacts.experiments.20261217_memory_in_action.motor")
    motors = [old.rebuild("sight:goal", i, DEV) for i in (7731, 7732, 7733)]
    probs = {}
    checks = {}
    for name, tag, mode in [
        ("native", "percept", "base"),
        ("nohistory", "percept+none", "intact"),
        ("learned", "percept", "intact"),
        ("latent", "percept+latent", "intact"),
        ("earlier_cut", "percept", "cut"),
        ("fixed", "percept+balanced", "intact"),
        ("general", "percept+latent+balanced", "intact"),
        ("matched", "percept+none+balanced", "intact"),
        ("general_cut", "percept+latent+balanced", "cut"),
    ]:
        net = S.Read(tag).eval().to(DEV)
        net.load_state_dict(
            torch.load(S.path(tag, 53782).with_suffix(".pt"), map_location=DEV, weights_only=True)
        )
        post = []
        diff = []
        for j in range(0, 96, 12):
            guard()
            rows = np.arange(j, j + 12)
            state = m.belief.initial(12, DEV)[3:], None
            z = []
            for lo in range(0, 5000, 128):
                sl = rows, slice(lo, lo + 128)
                x = d.h[sl].float().to(DEV)
                args = [x, d.first[sl], d.y[sl], d.r[sl], d.dead[sl], d.act[sl]]
                h, prior, nxt = posterior(m, net, *args, state, mode)
                if lo == 128:
                    # Shape-identical negative control. Destroy everything at and after the command at index 7.
                    u = [v.clone() for v in args]
                    u[0][:, 7:, 1:] = 0
                    u[0][:, 8:] = 0
                    for k in (2, 3, 4, 5):
                        u[k][:, 7:] = 0
                    check, aft, _ = posterior(m, net, *u, state, mode)
                    assert torch.equal(h[:, :8], check[:, :8])
                    assert not torch.equal(prior[:, 7], aft[:, 7])
                state = nxt
                z.append(h)
            post.append(torch.cat(z, 1)[np.arange(12)[:, None], sel[rows]])
        data["b"] = torch.cat(post).flatten(0, 1).half()
        out = []
        for ix in torch.arange(24000, device=DEV).split(256):
            out.append(torch.stack([net(data, ix)[0][:, 0].softmax(1) for net in motors]).mean(0))
        probs[name] = torch.cat(out).view(96, 250, 17).cpu().numpy()
        print("scored", name, flush=True)
    idx = (np.arange(96)[:, None], sel)
    a = d.act[idx].cpu().numpy()
    np.savez_compressed(S.cache / "motor.npz", action=a, eps=noise, selected=sel, **probs)
    w = np.random.default_rng(180513).multinomial(96, np.full(96, 1 / 96), 10000)
    grade = {}
    raw = {}
    for name, base in [
        ("learned", "native"),
        ("learned", "nohistory"),
        ("learned", "earlier_cut"),
        ("latent", "native"),
        ("latent", "nohistory"),
        ("general", "native"),
        ("general", "matched"),
        ("general", "general_cut"),
        ("fixed", "matched"),
        ("general", "fixed"),
    ]:
        tag = name + "-" + base
        grade[tag] = {}
        u, v = probs[name], probs[base]
        for k, both in [("all", np.ones(96, bool)), ("least_noise", noise < 0.101)]:
            mask = np.broadcast_to(both[:, None], a.shape)
            chosen = lambda q: np.log(np.take_along_axis(q, a[:, :, None], 2)[:, :, 0].clip(min=1.0e-15))
            for code, x in [
                ("tv", abs(u - v).sum(2) / 2),
                ("switched", u.argmax(2) != v.argmax(2)),
                ("logp", chosen(u) - chosen(v)),
            ]:
                z, y = assess.summary(x[None], w, mask)
                grade[tag][k + "_" + code] = z
                raw[tag + "__" + k + "_" + code] = y
    S.save("motor_transfer", grade)
    np.savez_compressed(R / "motor_transfer.npz", **raw)


if __name__ == "__main__":
    main()
