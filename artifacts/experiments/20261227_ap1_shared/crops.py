"""Changing the observation history and the target patch are different interventions."""

from forecast import D, R, REVIEW
from spatial_read import context
from unittest.mock import patch
import time, sys, json, dataclasses
import numpy as np


def draw(torch, M, t, m, cfg, life, st, requests):
    # Two independent groups in training. Here both use the same 8 levels
    # and all three choices use identical noise and outer contexts.
    den = m.denoiser
    c = life["c"]
    dev = life["before"].device
    k = den.k_max
    b = len(requests)
    sl = slice(t - 8, t + 1)

    def rep(v):
        return v[:, sl].expand(b * k, *v[:, sl].shape[1:])

    gen = torch.Generator(dev).manual_seed(33_091 + t)
    x0 = tuple(rep(u).contiguous() for u in life["P"].parts())
    fix = rep(c["fixation"]).clone()
    xy = M.CENTRES.to(dev)[requests.long()].repeat_interleave(k, 0)
    pixels = M.crop(c["frames"][0, t].expand(b * k, -1, -1, -1), xy)
    fix[:, -1] = xy
    sharp = m.perception.sharp(pixels)
    x0[1][:, -1] = sharp
    noise = tuple(torch.randn(u[:k].shape, device=dev, generator=gen).repeat(b, *([1] * (u.ndim - 1))) for u in x0)
    sg = torch.full((b * k, 9), 7, device=dev, dtype=torch.long)
    sg[:, -1] = torch.arange(k, device=dev).repeat(b)
    row = torch.arange(t, t + 9, device=dev).expand(b * k, -1)
    run = M.PlaceRun(
        den.place, st, torch.zeros_like(row), row, rep(c["position"]), rep(c["world"]), rep(c["episode"]), st.t
    )
    mem = m.belief.memory(rep(life["before"])), rep(life["record"]).to(dev)
    if dev.type == "cpu":
        mem = mem[0], mem[1].float()
    observed = []
    hook = den.register_forward_hook(lambda mod, args, y: observed.append(y))
    try:
        ref = M.shortcut_loss(
            den,
            x0,
            rep(c["prev_action"]),
            mem,
            fix,
            rep(c["episode"]),
            rep(c["valid"]),
            rep(c["position"]),
            cfg["shortcut"],
            torch.zeros(b * k, dtype=torch.bool, device=dev),
            False,
            [(sg, torch.full_like(sg, k.bit_length() - 1))] * 2,
            noise,
            run,
        )[:, -1]
    finally:
        hook.remove()
    assert len(observed) == 1
    pred = observed[0]
    repack = lambda v: v.float().unflatten(0, (b, k))
    # The physical answer must not move as only the requested crop changes.
    for q in (pred[0], pred[2]):
        vals = repack(q[:, -1])
        torch.testing.assert_close(vals, vals[:1].expand_as(vals), rtol=0, atol=2e-6)
    scale = 0.1 + 0.9 * sg[:, -1].float() / k
    n = sum(v[0, 0].numel() for v in x0)
    partial = [scale * (u[:, -1].float() - v[:, -1]).square().flatten(1).sum(1) / n for u, v in zip(pred, x0)]
    torch.testing.assert_close(sum(partial), ref, rtol=1.0e-5, atol=2.0e-7)
    cells = M.window(xy)
    y = M.cell_pixels(pixels).float() / 127.5 - 1
    light = x0[-1][:, -1]

    def appearance(code):
        rgb, _ = m.pixels(m.tsp.reconstruct(code, light, cells), light, cells)
        return (rgb.float() - y).square().flatten(1).mean(1)

    v = repack(torch.stack([ref, *partial, appearance(pred[1][:, -1]), appearance(sharp)], 1))
    assert torch.isfinite(v).all()
    return v.cpu().numpy()


def run(role, k, n, dev="cuda"):
    torch, Data, TR, J, m, cfg = context(dev, role, k)
    from saccade import model as M

    old = dev == "cpu"
    if not old:
        torch.cuda.set_per_process_memory_fraction(0.84)
        assert n == 144
    panel = J.Panel(Data.load_split(cfg))
    where = R / f"vision_{dev}_{k}_{n}"
    dest = R / f"crops_{dev}_{role}_{k}"
    dest.mkdir(exist_ok=True)
    start = time.monotonic()
    targets = np.linspace(0, 143, 48, dtype=int) if not old else np.array([1])
    with torch.no_grad(), TR.autocast(J.DEV, cfg):
        for i in targets:
            path = dest / f"{i:03d}.npz"
            if path.exists() and not old:
                continue
            eps = panel.worlds[i]
            if old:
                eps = [dataclasses.replace(eps[0], T=63)]
            rng = np.random.default_rng([0, eps[0].shard, eps[0].slot])
            count = sum(e.T + 1 for e in eps)
            original = Data.fixation_prior(rng, (count,))
            selectors = [(original[:, 0] - 1) * 7 + original[:, 1] - 1]
            if old:
                selectors.extend([selectors[0].copy(), (selectors[0] + 13) % 49])
            else:
                for body in ["old", "new"]:
                    with np.load(where / f"{body}_{i}.npz") as tape:
                        assert int(tape["uid"]) == i and len(tape["fix"]) == count
                        selectors.append(tape["fix"].astype(int))
            fixed = np.stack(selectors)
            times = np.sort(
                np.random.default_rng(84491 + int(i)).choice(
                    np.arange(8, count), size=3 if old else 12, replace=False
                )
            )
            rows = []
            pull = Data.gather
            for j, track in enumerate(selectors):

                def gather(*a):
                    c = pull(*a)
                    np.testing.assert_array_equal(c["fixation"][0], original)
                    c["fixation"][0] = M.CENTRES.numpy()[track]
                    return c

                with patch.object(Data, "gather", gather):
                    w, st = J.life(m, cfg, eps, [0, eps[0].shard, eps[0].slot])
                if hasattr(st, "rekey"):
                    st.rekey(m.denoiser.place.fields, st.t)
                rows.append(
                    np.stack(
                        [
                            draw(torch, M, int(t), m, cfg, w, st, torch.as_tensor(fixed[:, t], device=J.DEV))
                            for t in times
                        ]
                    )
                )
                del w, st
            matrix = np.stack(rows, 1)
            if old:
                np.testing.assert_allclose(matrix[:, 0], matrix[:, 1], rtol=0, atol=2.0e-7)
                np.testing.assert_allclose(matrix[:, :, 0], matrix[:, :, 1], rtol=0, atol=2.0e-7)
                assert np.abs(matrix[:, :, 0, :, 4] - matrix[:, :, 2, :, 4]).max() > 1e-6
                (D / f"crop_fixture_{role}_{k}.json").write_text(
                    json.dumps(
                        dict(
                            same_history_abs=float(np.abs(matrix[:, 0] - matrix[:, 1]).max()),
                            same_crop_abs=float(np.abs(matrix[:, :, 0] - matrix[:, :, 1]).max()),
                            other_crop_abs=float(np.abs(matrix[:, :, 0, :, 4] - matrix[:, :, 2, :, 4]).mean()),
                        ),
                        indent=1,
                    )
                    + "\n"
                )
            with path.with_suffix(".part").open("wb") as fd:
                np.savez_compressed(fd, t=times, locations=fixed[:, times], scores=matrix)
            path.with_suffix(".part").replace(path)
            print(role, k, i, round(time.monotonic() - start, 1), flush=True)
    if old:
        assert not torch.cuda.is_initialized()


def summarize(k):
    sys.path.insert(0, str(REVIEW))
    from paired import estimate

    a = []
    b = []
    ix = []
    for i in np.linspace(0, 143, 48, dtype=int):
        with (
            np.load(R / f"crops_cuda_new_{k}" / f"{i:03d}.npz") as s,
            np.load(R / f"crops_cuda_old_{k}" / f"{i:03d}.npz") as r,
        ):
            for v in ("t", "locations"):
                np.testing.assert_array_equal(s[v], r[v])
            a.append(s["scores"])
            b.append(r["scores"])
            ix.extend([i] * len(s["t"]))
    x = np.concatenate(a).astype(float)
    y = np.concatenate(b).astype(float)
    assert x.shape == y.shape == (576, 3, 3, 8, 6)
    report = dict(age=k, count=len(x), maps=48, order=["uniform", "AP1.5", "new"])
    for area, full in [("levels", False), ("pure", True)]:
        stats = report[area] = {}
        for j, component in enumerate(["all", "periphery", "fine", "light", "color", "reconstruction"]):
            b0, b1 = [m[:, :, :, 0, j] if full else m[:, :, :, :, j].mean(3) for m in (y, x)]
            tab = stats[component] = dict(previous=b0.mean(0), new=b1.mean(0))

            # Assign differences symmetrically to history or choice of current patch.
            def effects(scores):
                hist = ((scores[:, 2, 1] - scores[:, 1, 1]) + (scores[:, 2, 2] - scores[:, 1, 2])) * 0.5
                patch = ((scores[:, 1, 2] - scores[:, 1, 1]) + (scores[:, 2, 2] - scores[:, 2, 1])) * 0.5
                np.testing.assert_allclose(hist + patch, scores[:, 2, 2] - scores[:, 1, 1])
                return hist, patch

            hist0, patch0 = effects(b0)
            hist1, patch1 = effects(b1)
            contrast = dict(
                self_difference=b1[:, 2, 2] - b0[:, 1, 1],
                shared_uniform=b1[:, 0, 0] - b0[:, 0, 0],
                shared_old=b1[:, 1, 1] - b0[:, 1, 1],
                shared_new=b1[:, 2, 2] - b0[:, 2, 2],
                model=0.5 * ((b1[:, 2, 2] - b0[:, 2, 2]) + (b1[:, 1, 1] - b0[:, 1, 1])),
                history=0.5 * (hist0 + hist1),
                requested=0.5 * (patch0 + patch1),
            )
            np.testing.assert_allclose(
                contrast["self_difference"],
                contrast["model"] + contrast["history"] + contrast["requested"],
                atol=1.0e-9,
            )
            tab.update(dict(zip(contrast, estimate(list(contrast.values()), np.asarray(ix)))))
            if j in (0, 4):
                print(
                    area,
                    component,
                    *[np.round(tab[method], 6) for method in ("self_difference", "model", "history", "requested")],
                )
    (D / f"crops_{k}.json").write_text(
        json.dumps(report, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarize(int(sys.argv[2]))
    else:
        run(sys.argv[1], int(sys.argv[2]), 144, sys.argv[3])
