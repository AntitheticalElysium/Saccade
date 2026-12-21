"""Final component check of the revised Mamba recipe, without a reward field in the write."""

import balanced_eval as B
from balanced_eval import S, torch, DEV, np, setup, cache, seeds, assess, copy, STEPS, guard
from gates_read import Gates
import sys, gc

tags = ["state", "state+nogates"]


def experiment():
    m = S.I.model("control", DEV)
    S.getnet = Gates
    train = B.populate(m, True)
    d = S.dataset(m, 37, 41)
    for seed in seeds:
        for tag in tags:
            S.fit(m, train, d, tag, seed)
    del train, d
    gc.collect()
    torch.cuda.empty_cache()
    fresh = B.populate(m, False)
    forward = copy(S.run_epoch, {}, [("5000", str(STEPS))])
    scores = {}
    for name in tags:
        for seed in seeds:
            net = Gates(name).eval().to(DEV)
            net.load_state_dict(
                torch.load(S.path(name, seed).with_suffix(".pt"), map_location=DEV, weights_only=True)
            )
            with torch.no_grad():
                sl = slice(0, 128)
                h = fresh.h[:4, sl].float().to(DEV)
                args = (
                    fresh.first[:4, sl],
                    fresh.y[:4, sl],
                    fresh.r[:4, sl],
                    fresh.dead[:4, sl],
                    fresh.act[:4, sl],
                )
                first, y, r, done, act = args
                _, msg, _ = net(m, h, *args, None, "intact")
                _, sham, _ = net(
                    m, h, first, y.roll(1, 1), r.roll(1, 1), done.roll(1, 1), act, None, "intact"
                )
                assert torch.equal(msg, sham)
                # At t, destroy the current action, the observation that follows it and the whole future.
                changed = h.clone()
                changed[:, 25:, 1:] = 0.0
                changed[:, 26:, 0] = 0.0
                _, alternative, _ = net(m, changed, *args, None, "intact")
                assert torch.equal(msg[:, :26], alternative[:, :26])
                for mode in ("intact", "cut"):
                    values, _ = forward(m, net, fresh, mode)
                    scores.setdefault(name + "_" + mode, []).append(values)
            print("revised", name, seed, flush=True)
    np.savez_compressed(cache / "revised.npz", **{k: np.stack(a) for k, a in scores.items()})


def grade():
    alt = "percept+latent+balanced"
    baseline = "percept+none+balanced"
    pairs = [(tags[0], tags[1]), *((tag, other) for tag in tags for other in (alt, baseline))]
    assess.grade("revised", tags + [alt, baseline], pairs, seeds)
    q = dict(np.load(cache / "revised.npz"))
    p = dict(np.load(cache / "prospective.npz"))
    q.update({alt: p[alt], baseline: p[baseline]})
    for t in tags:
        q[t] = q[t + "_intact"]
    pairs += [(t, t + "_cut") for t in tags]
    r = {}
    raw = {}
    weights = np.random.default_rng(18505).multinomial(24, np.full(24, 1 / 24), 10000)
    for x, y in pairs:
        shape = (3, 4, 24)
        u = (q[x].astype(float) - q[y].astype(float)).sum(3).mean(2).reshape(shape)
        row = {}
        for k, v in zip(["standard", "clocks", "damage", "both", "all"], [*u.transpose(1, 0, 2), u.mean(1)]):
            row[k] = dict(
                mean=float(v.mean()),
                ci=np.quantile(weights @ v.mean(0) / 24, [0.0125, 0.9875]).tolist(),
                seeds=v.mean(1).tolist(),
            )
            raw[x + "__" + y + "__" + k] = v
        r[x + "-vs-" + y] = row
    S.save("revised_test", r)
    np.savez_compressed(S.R / "revised_test.npz", **raw)


if __name__ == "__main__":
    if "grade" not in sys.argv:
        setup()
        experiment()
    grade()
