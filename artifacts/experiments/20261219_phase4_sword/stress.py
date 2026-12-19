"""Exploratory long-record probe. Supply identical cached data to every model."""

from pilot import M, T, torch, np, CK, RUN, load, configure, ROOT, DEV, SEED, gpu_check, save
from saccade.eval import s1 as S
from saccade import data as D
import time
from grade import estimates


@torch.no_grad()
def sample(m, ob, c, rng, source=None):
    n, t = ob.p.shape[:2]
    den = m.denoiser
    with T.autocast(DEV, m.cfg):
        fix = ob.fix
        patch = torch.arange(t, device=DEV) % 8
        use = (patch >= 2) & (patch <= 5)
        if source is not None:
            ob = ob.replace(
                *(
                    torch.where(use.view(1, t, *[1] * (y.ndim - 2)), v.to(y.dtype), y)
                    for v, y in zip(source, ob.parts())
                )
            )
        r, after = m.record.scan(ob.p, c["first"], m.record.zero(n, DEV))
        z = m.belief.tokens(m.belief.percept_embed(ob, after), c["reward"], c["terminated"], c["action"])
        del after
        y, _ = m.belief(z, m.belief.initial(n, DEV), backend="contiguous")
        prior = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1)

        def pad(z, v=0):
            return torch.cat([torch.full_like(z[:, :8], v), z], 1)

        mem = (pad(m.belief.memory(prior)), pad(r))
        del r
        pos, ts, ep, valid = (pad(c[k]) for k in ["position", "ts", "episode", "valid"])
        ff = pad(fix, 1)
        p = den.place.run(den.place.empty(n, 8, DEV), pos, ts, ff, ep, valid, 8)
        noise = torch.Generator(device=DEV).manual_seed(rng)
        sig = [torch.randint(8, (n, t), generator=noise, device=DEV) for _ in range(2)]
        tau = [s.float() / 8 for s in (sig[0], sig[1], sig[0])]

        def noisy(x, a):
            e = torch.randn(x.shape, dtype=x.dtype, device=DEV, generator=noise)
            b = M._bcast(a, x)
            return pad(x * b + e * (1 - b))

        parts = tuple(noisy(q, a) for q, a in zip(ob.parts(), tau))
        code = tuple(pad(M.shortcut_code(a, 3, 8)) for a in sig)
        p.scale = pad(0.9 * tau[0] + 0.1)
        out = den(parts, code, pad(c["prev_action"], -1), mem, ff, ep, valid, p, pos=pos)
        out = tuple(z[:, 8:].float() for z in out)
        diff = [
            ((v - z.float()).square().flatten(2).mean(2) * (0.9 * a + 0.1))
            for v, z, a in zip(out, ob.parts(), tau)
        ]
        g1 = sum(e * w for e, w in zip(diff, [1296, 576, 8])) / 1880
        return torch.stack([*diff, g1], 2).cpu().numpy(), tuple(v.clamp(-3, 3) for v in out)


def summary():
    z = np.load(ROOT / "stress.npz")
    inp = z["error"].astype(float)
    # baseline, baseline cache, control, control cache, Sword, Sword cache, Sword+old belief, Sword+old place, original with fine off
    windows = np.arange(128)
    out = {}
    for tag, mask in [
        ("early", windows < 32),
        ("later", windows >= 32),
        ("late_probe", (windows >= 32) & (windows % 8 == 6)),
        ("all_probe", windows % 8 == 6),
    ]:
        d = {}
        for k, j in [("total", 3), ("fine", 1), ("scene", 0)]:
            vals = inp[:, :, mask, j].mean(2)
            for a, b, key in [
                (4, 0, "sword"),
                (2, 0, "control"),
                (4, 2, "diff"),
                (6, 0, "old_belief"),
                (7, 0, "old_place"),
                (8, 0, "off"),
            ] + (
                [(3, 1, "real_cache"), (5, 3, "cache_difference"), (5, 1, "cache_start")]
                if "probe" in tag
                else []
            ):
                d[k + "_" + key] = (vals[:, a] - vals[:, b]) * 100 / vals[:, b].mean()
        out[tag] = estimates(z["ids"], d)
        print(tag, {k: np.round(v, 2) for k, v in out[tag].items() if k.startswith("total_")}, flush=True)
    save("stress.json", out)


@torch.no_grad()
def run():
    configure()
    z = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    ep = S.episodes(z)
    total = z["ep_T"]
    tape = np.load(CK.parent / "s1/results.samples.npz")["gaze_history"]
    offset = D.frame_offsets(ep)
    old = np.load(ROOT / "native_start.npz")["ids"]
    ids = np.random.default_rng(SEED + 9122).permutation(np.setdiff1d(np.flatnonzero(total >= 127), old))[:96]
    assert len(ids) == 96
    models = [load(name)[0] for name in [None, "real", "sword"]]
    from rollout import creatures

    reader = S.load_reader(CK.parent / "s1/results.reader.pt", CK, DEV)
    b = 4
    parts = []
    tic = time.monotonic()
    for i in range(0, len(ids), b):
        if i % 16 == 0:
            gpu_check()
        path = RUN / f"late{i}.npy"
        if not path.exists() or not (RUN / f"source{i}.npz").exists():
            rows = [
                [(int(e), q + 1, t, *tape[offset[e] + t]) for t in range(128)]
                for q, e in enumerate(ids[i : i + b])
            ]
            c = T.tensors(D.gather(ep, rows, sensor=models[0].cfg["memory"]["sensor"]), DEV)
            with T.autocast(DEV, models[0].cfg):
                obs = models[0].perception(c["frames"], c["fixation"])
            _, cache = sample(models[0], obs, c, 792041 + i)
            rng = torch.Generator(device=DEV).manual_seed(792041 + i)
            tau = torch.randint(8, (b, 128), generator=rng, device=DEV)
            np.savez_compressed(
                RUN / f"source{i}.npz",
                actual=creatures(reader, obs.p, obs.v).cpu().numpy().astype("u1"),
                pred=creatures(reader, cache[0], cache[2]).cpu().numpy().astype("u1"),
                tau=tau.cpu().numpy(),
            )
            same = 597821 + i
            arr = []
            for m in models:
                for source in (None, cache):
                    arr.append(sample(m, obs, c, same, source)[0])
            s = models[2]
            for owner, name, base in [
                (s, "belief", models[0].belief),
                (s.denoiser, "place", models[0].denoiser.place),
            ]:
                original = getattr(owner, name)
                setattr(owner, name, base)
                try:
                    arr.append(sample(s, obs, c, same)[0])
                finally:
                    setattr(owner, name, original)
            pl = models[0].denoiser.place
            fn = pl.inject

            def cut(i, h, r):
                r = r.clone()
                r[:, :, 81:90] = 0
                return fn(i, h, r)

            pl.inject = cut
            try:
                arr.append(sample(models[0], obs, c, same)[0])
            finally:
                del pl.inject
            np.save(path, np.stack(arr, 1))
        parts.append(np.load(path))
        if i % 16 == 0:
            print(
                i, round(time.monotonic() - tic, 2), int(torch.cuda.max_memory_allocated() / 2**20), flush=True
            )
    events = [dict(np.load(RUN / f"source{i}.npz")) for i in range(0, len(ids), b)]
    np.savez_compressed(
        ROOT / "source.npz", ids=ids, **{key: np.concatenate([e[key] for e in events]) for key in events[0]}
    )
    np.savez_compressed(ROOT / "stress.npz", ids=ids, error=np.concatenate(parts))
    summary()


if __name__ == "__main__":
    run()
