"""Separate global offsets from scene-specific work. Compare interleaving the trained stream to frozen K/V replay."""

from tape import RUN, SEEDS, C, GR, packet, load, world, torch, np, sites, save, guard
from tokens import Eye
from pool import Pool
from scipy.special import softmax
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20261220_eye_decision"))
import compare as E


@torch.no_grad()
def test(mode):
    guard()
    torch.set_num_threads(1)
    cls = Pool if mode == "pool" else Eye
    den, _ = world()
    z = torch.load(RUN / "raw_dev.pt", map_location="cpu", weights_only=True)
    x = torch.from_numpy(load("dev", "x"))
    kv = torch.from_numpy(load("dev", "kv"))
    ep = sites("dev")[:, 0]
    idx = np.argsort(ep, kind="stable")
    perm = np.empty(len(ep), int)
    perm[idx] = np.roll(idx, len(ep) // 2)
    assert np.all(ep[perm] != ep)
    effects = []
    logs = []
    for seed in SEEDS:
        guard()
        ck = torch.load(RUN / f"{mode}{seed}_head.pt", map_location="cpu", weights_only=True)
        head = cls(mode)
        head.load_state_dict(ck["model"])

        def inputs(a):
            return (a.float() - ck["mean"]) / ck["std"]

        plan = torch.tensor(np.load(RUN / f"intent{seed}.npz")["dev"]) if mode == "intent" else None
        # Live interleaving with world keys (plus an independent same-size provisional distribution).
        state = head.token.first.expand(len(z[0]), -1)
        p = None if plan is None else plan[: len(z[0])]
        if p is not None:
            state = state + head.plan(p)

        def hook(i, q, pair):
            nonlocal state
            state = head.token.blocks[i](state, pair, q)

        h, k = packet(den, z, hook)
        base = inputs(GR.take_windows(h, C.WIN))
        ref = head.finish(base, head.token.end(state))
        full = head(base, k, p)
        torch.testing.assert_close(ref, full, rtol=1e-4, atol=0.0001)
        changes = []
        for i in range(0, len(x), 64):
            sel = slice(i, i + 64)
            changes.append(head.token(kv[sel], seed=None if plan is None else head.plan(plan[sel])))
        codes = torch.cat(changes)
        projected = head.out(codes)
        variation = (projected.mean(0).square().mean() / projected.square().mean()).item()
        # Constant leave-one-game-out reply, unrelated full reply, and centered deviation.
        summ = torch.zeros(ep.max() + 1, 48).index_add_(0, torch.from_numpy(ep), codes)
        mu = (codes.sum(0) - summ[ep]) / (len(ep) - torch.tensor(np.bincount(ep)[ep])[:, None])
        table = {}
        for name, v in (
            ("true", codes),
            ("constant", mu),
            ("foreign", codes[perm]),
            ("centered", codes - mu),
            ("denied", None),
        ):
            result = []
            for i in range(0, len(x), 64):
                result.append(head.finish(inputs(x[i : i + 64]), v[i : i + 64] if v is not None else None))
            table[name] = torch.cat(result).numpy().astype(float)
        first = np.load(RUN / f"{mode}{seed}_scores.npz")["on"]
        err = float(abs(table["true"] - first).max())
        assert err < 0.0001
        prob = {a: softmax(v.sum(-1) / 0.125, axis=1) for a, v in table.items()}
        effects.append(prob)
        logs.append(
            dict(
                seed=seed,
                response_mean_fraction=variation,
                live_mask_max=float((full - ref).abs().max()),
                logit_error=err,
                tv={
                    n: float(0.5 * np.abs(q[E.ordinary] - prob["true"][E.ordinary]).sum(1).mean())
                    for n, q in prob.items()
                },
            )
        )
        print(mode, logs[-1], flush=True)
    out = {}
    for key in ["visual", "joint", "changed", "death", "zombie", "pay"]:
        values, mask = E.metrics[key]
        pairs = ["constant", "foreign", "centered", "denied"]
        panel = np.stack(
            [np.stack([np.sum((d["true"] - d[tag]) * values, 1) for tag in pairs], 1) for d in effects]
        )
        stats = E.grouped(mask, panel.mean(0))
        out[key] = {
            k: dict(est=a.tolist(), fits=panel[:, mask, j].mean(1).tolist())
            for j, (k, a) in enumerate(zip(pairs, stats))
        }
    save("source_" + mode, dict(logs=logs, real_minus_control=out))


if __name__ == "__main__":
    for m in sys.argv[1:]:
        test(m)
