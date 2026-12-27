"""Can future prediction error rank plausible current alignments offered by perception?"""

import sys
import time
import json
import numpy as np
from stretch import D, H as HERE, TR, M, DEV, P, YAW, FILE, torch, episode, intervention

sys.path.insert(0, str(HERE.parent / "20261227_spatial_belief"))
import often as O

GAMES = list(range(26, 48, 2)) + [48] + list(range(50, 95, 4))


def observe(w, t):
    # Use the same appearance measurement as the earlier diagnostic. Only
    # the current and earlier views are available at the time of the query.
    geom = w["c"]["position"][0, : t + 1].float().cpu().numpy().astype(float)
    v = geom[:, :12].reshape(-1, 3, 4)
    face = np.arctan2(v[:, 2, 1], v[:, 2, 0])
    eye = geom[:, 336:339]
    xyz = geom[:, 12:336].reshape(-1, 81, 4)
    relative = np.concatenate([O.turn(xyz[..., :2] - eye[:, None, :2], -face[:, None]), xyz[..., 2:3]], -1)
    appearance = w["P"].p[0, : t + 1].float().cpu().numpy()
    return face, eye, xyz, relative, appearance


def propose(episode_id, w, t, err, norm):
    # Work in coordinates centered on this camera. Its believed location
    # is the origin. The synthetic error changes only already filed points.
    yaw, eye, xyz, rel, p = observe(w, t)
    mean, std = norm
    code = (p - mean) / (std + 1e-6)
    code /= np.linalg.norm(code, axis=-1, keepdims=True).clip(1.0e-12)
    mask = xyz[..., 3] < 25.0
    rp = xyz[..., :3].copy()
    rp[..., :2] = O.turn(xyz[..., :2] - eye[t, :2], err[2] * YAW) + err[:2]
    initial = np.array([0.0, 0.0, yaw[-1]])
    row, cell = np.nonzero(mask[: t - 64])
    assert len(row) and row.max() < t - 64
    rng = np.random.default_rng([8, episode_id, t])
    jump, hints = O.ask(initial, t, (None, rel, mask, code), rp.astype(np.float32), row, cell, len(row), rng)
    # Entries, eligibility and code are identical under all offsets.
    return np.vstack([np.zeros(3), jump / [1.0, 1.0, YAW]]), hints


def losses(model, cfg, w, st, i, t, delta, check=False):
    c = w["c"]
    sl = slice(t - P, t + 64)
    row = torch.arange(t, t + P + 64, device=DEV)[None]
    x = tuple(q[:, sl].float() for q in w["P"].parts())
    memo = model.belief.memory(w["before"][:, sl]), w["record"][:, sl].to(DEV)
    boot = torch.zeros(1, dtype=torch.bool, device=DEV)
    rng = torch.Generator(DEV).manual_seed(7591 * i + t)
    sc = cfg["shortcut"]
    levels = [M.shortcut_levels((1, P + 64), sc["k_max"], boot, DEV, rng) for _ in range(2)]
    noise = tuple(torch.randn(q.shape, device=DEV, generator=rng) for q in x)

    def display(diff):
        s = intervention(st, t, st.eye[0, t + P], diff)
        read = M.PlaceRun(
            model.denoiser.place,
            s,
            torch.zeros_like(row),
            row,
            c["position"][:, sl],
            c["world"][:, sl],
            c["episode"][:, sl],
            t + 64 + P,
        )
        value = M.shortcut_loss(
            model.denoiser,
            x,
            c["prev_action"][:, sl],
            memo,
            c["fixation"][:, sl],
            c["episode"][:, sl],
            c["valid"][:, sl],
            c["position"][:, sl],
            sc,
            boot,
            False,
            levels=levels,
            noise=noise,
            place=read,
        )[0, P:]
        return value.float()

    q = torch.stack([display(u) for u in [*delta, None, np.zeros(3)]])
    if check:
        torch.testing.assert_close(q[0], display(delta[0]), atol=0, rtol=0)
    return q.cpu().numpy()


def remaining(error, jumps):
    turn = jumps[:, 2] * YAW
    rotate = O.turn(error[:2] - jumps[:, :2], -turn)
    angular = ((error[2] * YAW - turn + np.pi) % (2 * np.pi) - np.pi) / YAW
    return np.c_[rotate, angular]


@torch.no_grad()
def run(test):
    torch.cuda.set_per_process_memory_fraction(0.78)
    TR.pin_kernels()
    ck = torch.load(FILE, map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    m = M.M0(cfg).to(DEV).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    norm = np.concatenate(
        [np.load(O.LIVES / f"maze-{j:02d}.npz")["look"].astype(np.float32) for j in range(1, 5)]
    )
    norm = norm.mean((0, 1)), norm.std((0, 1))
    tic = time.monotonic()
    for i in [0] if test else GAMES:
        path = HERE / "run" / f"choices-{i:02d}.npz"
        if path.exists():
            continue
        with TR.autocast(DEV, cfg):
            w, st, size = episode(m, cfg, i)
            sequence = np.random.default_rng([1330, i]).permutation([0.25, 0.5, 1.0])
            collected = []
            for t, rad in zip([256, 512, 768], sequence):
                rng = np.random.default_rng([6172, i, t])
                az = rng.uniform(-np.pi, np.pi)
                for turn in [False, True]:
                    v = rad * np.array([np.cos(az), np.sin(az), rng.choice([-1.0, 1.0]) if turn else 0.0])
                    jumps, info = propose(i, w, t, v, norm)
                    distance = remaining(v, jumps)
                    np.testing.assert_allclose(distance[0], v, atol=1.0e-12)
                    np.testing.assert_allclose(remaining(v, v[None]), 0, atol=1.0e-12)
                    if test:
                        # Deliberately destroy the future after the cue.
                        future = w["P"].p[:, t + 1 :].clone()
                        w["P"].p[:, t + 1 :] = 15.0
                        other, signals = propose(i, w, t, v, norm)
                        np.testing.assert_array_equal(jumps, other)
                        np.testing.assert_array_equal(signals, info)
                        w["P"].p[:, t + 1 :] = future
                    a = losses(m, cfg, w, st, i, t, distance, test)
                    collected.append(
                        dict(
                            radius=rad,
                            turn=turn,
                            when=t,
                            error=v,
                            offers=jumps,
                            hints=info,
                            residual=distance,
                            loss=a,
                        )
                    )
            ans = {k: np.stack([r[k] for r in collected]) for k in collected[0]}
            assert np.isfinite(ans["loss"]).all()
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, **ans, maze=i, size=size)
            path.with_suffix(".tmp").replace(path)
            print("complete", i, size, round(time.monotonic() - tic, 1), flush=True)
        del w, st
        D.shard.cache_clear()


def report():
    data = [dict(np.load(HERE / "run" / f"choices-{i:02d}.npz")) for i in GAMES]
    assert len(data) == 24
    runs = np.random.default_rng(1682).integers(0, len(data), size=(6000, len(data)))

    def get(k):
        return np.stack([d[k] for d in data])

    def ci(x):
        by = x.mean(1)
        return [by.mean(), *np.quantile(by[runs].mean(1), [0.025, 0.975])]

    out = {}
    for r, key in enumerate(["translation", "turn"]):
        e = get("residual")[:, r::2]
        vals = get("loss")[:, r::2].astype(float)
        early = vals[:, :, :, 1:32].mean(-1)
        late = vals[:, :, :, 32:].mean(-1)
        score = np.linalg.norm(e, axis=-1)
        delta = np.linalg.norm(e[..., :2], axis=-1)
        angle = np.abs(e[..., 2]) * 20.0
        choose = early[:, :, :3].argmin(-1)
        row = out[key] = {
            "n": int(choose.size),
            "choice": np.bincount(choose.ravel(), minlength=3),
            "correct_prior_best": ci(early[:, :, 4] < early[:, :, 0]),
            "null_beats_displaced": ci(early[:, :, 3] < early[:, :, 0]),
            "null_beats_all": ci(early[:, :, 3] < early[:, :, :3].min(-1)),
        }
        choices = np.zeros_like(choose)
        for name, index in [
            ("unchanged", choices),
            ("narrow", choices + 1),
            ("wide", choices + 2),
            ("best_possible", score.argmin(-1)),
            ("based_on_next_image", early[:, :, :3].argmin(-1)),
            ("one_frame", vals[:, :, 0:3, 1].argmin(-1)),
            ("later_best", late[:, :, :3].argmin(-1)),
        ]:

            def take(z):
                return np.take_along_axis(z, index[..., None], -1)[..., 0]

            good = (take(delta) < 0.25 - 1e-8) & (take(angle) < 5 - 1e-8)
            error = take(score)
            qual = take(late)
            bad = error - score[:, :, 0]
            summary = dict(
                joint=ci(good),
                better=ci(bad < -0.01),
                worse=ci(bad > 0.01),
                bad_jump=ci(bad > 0.25),
                later_gain=ci(late[:, :, 0] - qual),
                before=ci(score[:, :, 0]),
                after=ci(error),
                xy=ci(take(delta)),
                degrees=ci(take(angle)),
                relative_loss=qual.mean() / late[:, :, 0].mean(),
            )
            row[name] = summary
            print(
                key,
                name,
                "better, worse",
                np.round([summary["better"][0], summary["worse"][0]], 3),
                "joint",
                np.round(summary["joint"], 3),
                "after",
                np.round(summary["after"], 3),
                "rel",
                round(summary["relative_loss"], 3),
            )
    (HERE / "choices.json").write_text(
        json.dumps(out, allow_nan=False, default=lambda a: a.tolist(), indent=1) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(sys.argv[1] == "test")
