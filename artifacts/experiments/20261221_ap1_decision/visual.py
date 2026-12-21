"""Image safety under interventions in the same trained belief. Reads of the recorded history only."""

import inside as I
from inside import torch, DEV, np, R, cache, sys, json, setup, guard
import time
from importlib import import_module

modes = ("native", "all", "none")


@torch.no_grad()
def beliefs():
    m = I.model("control", DEV)
    data = I.dataset(m, 37, 41)
    for mode in modes:
        path = cache / f"prior_{mode}.npy"
        if path.exists():
            continue
        name = "all" if mode == "native" else mode
        net = I.Correction().to(DEV)
        net.load_state_dict(torch.load(cache / f"inside_{name}.pt", weights_only=True, map_location=DEV))
        net.eval()
        states = []
        hook = m.belief.final_norm.register_forward_hook(
            lambda mod, x, y, storage=states: storage.append(y.float().cpu().numpy())
        )
        read = "base" if mode == "native" else "intact"
        out, _ = I.epoch(m, net, data, name, read)
        hook.remove()
        np.testing.assert_array_equal(out, np.load(cache / f"inside_{name}.npz")[read])
        h = np.concatenate([np.concatenate(states[i : i + 40], axis=1) for i in range(0, len(states), 40)])
        assert h.shape == (96, 5000, 256) and np.isfinite(h).all()
        np.save(path, h)
        print("collected", mode, flush=True)
        del states, h


def summarise():
    a = dict(np.load(cache / "safety.npz"))
    results = {}
    w = np.random.default_rng(32111).multinomial(96, np.full(96, 1.0 / 96), 10000)
    for name, ud in a.items():
        x = ud.mean(1, dtype=float)
        row = dict(zip(modes, x.mean(0).tolist()))
        for i, j in [(1, 0), (2, 0), (1, 2)]:
            v = (w @ x[:, i]) / (w @ x[:, j]) - 1
            row[modes[i] + "-vs-" + modes[j]] = [
                float(x[:, i].mean() / x[:, j].mean() - 1),
                *np.quantile(v, [0.0125, 0.9875]).tolist(),
            ]
        results[name] = row
    (R / "safety.json").write_text(json.dumps(results, indent=1) + "\n")
    print(results, flush=True)


@torch.no_grad()
def run():
    setup()
    beliefs()
    torch.cuda.empty_cache()
    E = import_module("artifacts.experiments.20261220_law_demand.evaluate")
    TL, TR, M, T = E.TL, E.TR, E.M, E.T
    m, opt, head, cfg = TL.load("control")
    del opt
    snapshot = torch.load(
        I.P / "20261220_law_demand/run/control_1800.pt", weights_only=False, map_location="cpu", mmap=True
    )
    missing, extra = m.load_state_dict(snapshot["model"], strict=False)
    assert not extra and not [k for k in missing if k.startswith(("belief.", "denoiser.", "outcome."))]
    assert not head.with_belief
    m.eval().requires_grad_(False)
    hs = [np.load(cache / f"prior_{mode}.npy", mmap_mode="r") for mode in modes]
    ids = np.arange(37 * 24, 41 * 24)
    starts = np.arange(64, 4928, 64)
    selected = np.random.default_rng(83240).choice(starts, size=5, replace=False)
    selected.sort()
    print("safety windows", selected, flush=True)
    outputs = {k: np.zeros((len(ids), 5, 3)) for k in ("periphery", "fine", "light")}
    for g in range(0, len(ids), 4):
        guard()
        streams = [TR.Stream(int(uid), E.R.data(int(uid)), m) for uid in ids[g : g + 4]]
        for st in streams:
            assert st.n >= 5000
        pos = np.stack([np.cumsum(st.z["valid"][:5000] & ~st.z["first"][:5000]) - 1 for st in streams])
        # Reconstruct the clean record through the original factual prefix without storing every intermediate state.
        rec = m.record.zero(4, DEV)
        hist = torch.stack([st.xw.p[:5000].float() for st in streams])
        first = torch.tensor(np.stack([st.z["first"][:5000] for st in streams]), device=DEV)
        assert not m.record.fovea
        times = 0
        for j, at in enumerate(selected):
            for st in streams:
                st.t = int(at)
            c, pf, ts = TR.chunk(streams)
            t = T.tensors(c, DEV)
            for off in range(times, at - 8, 128):
                sl = slice(off, min(off + 128, at - 8))
                rec = m.record.scan(hist[:, sl], first[:, sl], rec)[1][:, -1].clone()
            times = int(at) - 8
            rin, _ = m.record.scan(pf.p, t["first"], rec)
            ix = pos[np.arange(4)[:, None], ts]
            for im, states in enumerate(hs):
                pri = torch.as_tensor(states[np.arange(g, g + 4)[:, None], ix.clip(0)], device=DEV)
                pri = pri * (~t["first"])[..., None]
                with T.autocast(DEV, cfg):
                    memo = (m.belief.memory(pri), rin)
                    for draw in range(2):
                        torch.manual_seed(618743 + g * 100 + j * 2 + draw)
                        E.STASH.clear()
                        pl = TR.MM.WorldReads(
                            head,
                            m.denoiser,
                            [(st.xw, ts[b]) for b, st in enumerate(streams)],
                            pf.fix,
                            state={},
                        )
                        E.cellwise(
                            m.denoiser,
                            pf.parts(),
                            t["prev_action"],
                            memo,
                            pf.fix,
                            t["episode"],
                            t["valid"],
                            cfg["edm"]["shortcut"],
                            torch.zeros(4, dtype=torch.bool, device=DEV),
                            True,
                            place=pl,
                            pos=t["position"],
                        )
                        valid = t["valid"][:, 8:] & ~t["first"][:, 8:]
                        for key, x in zip(outputs, E.STASH[0]):
                            val = x[:, 8:].float()
                            if val.ndim == 3:
                                val = val.mean(2)
                            outputs[key][g : g + 4, j, im] += (
                                (val * valid).sum(1) / valid.sum(1)
                            ).cpu().numpy() / 2
            if j == 4:
                print("completed", g + 4, flush=True)
        for st in streams:
            st.xw.model = None
        del streams, pf, t, hist
    np.savez_compressed(cache / "safety.npz", **outputs)
    np.savez_compressed(R / "safety_samples.npz", worlds=ids, offset=selected, **outputs)
    summarise()


if __name__ == "__main__":
    run()
