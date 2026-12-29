"""Read-only persistent outcome replay with a controlled memory-to-eye channel."""

from unittest.mock import patch
import sys, json, gc
import numpy as np
from forecast import D, R, REVIEW, setup


def sample(meta, world):
    t = meta["clock"][world]
    valid = (t >= 64) & (meta["step"][world] >= 8)
    rng = np.random.default_rng([4481, int(world)])
    masks = []
    for cut, n in [
        (valid, 8),
        (meta["reward"][world] != 0, 8),
        (meta["dhealth"][world] < 0, 8),
        (meta["death"][world], 4),
    ]:
        keep = np.zeros_like(valid)
        ix = np.nonzero(valid & cut)[0]
        keep[rng.permutation(ix)[:n]] = True
        masks.append(keep)
    take = np.stack(masks, 1)
    return t[take.any(1)].astype(int), take[take.any(1)]


def observe(p, m, cfg, i):
    rs = []
    frames = []
    original = m.belief.percept_embed
    gather = p.DATA.gather

    def remember(pe, record):
        rs.append(record)
        return original(pe, record)

    def hold(*a, **k):
        sample = gather(*a, **k)
        frames.append(p.torch.as_tensor(sample["frames"]))
        return sample

    with patch.object(m.belief, "percept_embed", remember), patch.object(p.DATA, "gather", hold):
        e = p.encode(m, cfg, i)
    assert len(frames) == 1
    e["frames"] = frames[0]
    e["after_record"] = p.torch.cat(rs, 1)
    return e


def history(p, m, cfg, e, remove):
    empty = m.denoiser.place.store(1, 8, "cpu", blank=8) if remove else None
    records = []
    capture = m.belief.register_forward_pre_hook(lambda mod, args, kw: records.append((args, kw)), with_kwargs=True)
    try:
        before, after, st = p.TRAIN.live(m, cfg, e["c"], e["pe"], e["e"], None, None, other=empty)
    finally:
        capture.remove()
    assert len(records) == (before.shape[1] + 63) // 64
    return before, after, records


def encoder_moment(m, history, t):
    (tokens, carry, seq), kw = history[2][t // 64]
    k = t % 64
    if k:
        _, carry = m.belief(tokens[:, : 2 * k], carry, seq[:, : 2 * k], fresh=kw["fresh"][:, :k])
    return carry


def make_eye(p, m, eye):
    from saccade import gaze_rollout as gr

    torch, M = p.torch, p.M
    den = m.denoiser
    params = eye["settings"]
    head = gr.LookHead(len(eye["mean"]), params["hidden"]).eval().requires_grad_(False)
    head.load_state_dict(eye["published"])
    pt = torch.arange(81)
    a = torch.cat([(pt % 9)[:, None] * den.f_space, (pt // 9)[:, None] * den.f_space], -1)
    rot = torch.cat([a, a.new_zeros(1 + den.K, a.shape[1])])[None, None, None]

    def look(e, t, hist, noise):
        if not eye["served_version"]:
            return torch.full((49,), 1.0 / 49.0)
        c = e["c"]
        s = slice(t, t + 1)
        x = e["pe"]
        # Every selected moment is inside a life. The previous frame's
        # completed record is exactly the pre-update record.
        assert not c["first"][0, t]
        rng = torch.Generator().manual_seed(noise)
        corrupt = lambda z: 0.875 * z + 0.125 * torch.randn(z.shape, generator=rng)
        prev = c["prev_action"][:, s]
        base = gr.physical_base(
            den,
            corrupt(x.p[:, s]),
            corrupt(x.v[:, s]),
            e["after_record"][:, t - 1 : t],
            torch.full_like(prev, M.shortcut_code(7, 3, 8)),
            prev,
        )
        angle = den.time_angles(torch.tensor(0.0), c["position"][:, s]).unsqueeze(-3)
        context = m.belief.memory(hist[0][:, s])
        h = gr.current_tokens(den, base, context, (rot.cos(), rot.sin()), (angle.cos(), angle.sin()))
        feat = gr.take_windows(h, M.WINDOWS)
        return gr.probabilities(
            head, feat, eye["mean"], eye["std"], params["temperature"], params["inference_share"]
        )[0]

    return look


def reduce_resolution(rgb, F):
    x = rgb.reshape(49, 3, 7, 3, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7).float()
    low = F.interpolate(F.adaptive_avg_pool2d(x, 3).round(), size=(7, 7), mode="bilinear", align_corners=False)
    return low.view(49, 3, 3, 3, 7, 7).permute(0, 1, 4, 2, 5, 3).reshape_as(rgb).round().to(rgb.dtype)


def site(p, m, e, t, arms, where, seed):
    torch, M = p.torch, p.M
    F = torch.nn.functional
    c = e["c"]
    s = slice(t, t + 1)
    assert not c["first"][0, t] and not c["first"][0, t + 1]
    # Complete the eye decisions with no access to this frame's crop
    # or action, or anything about the following observation.
    eyes = torch.stack([where(e, t, h, seed) for h in arms])
    torch.testing.assert_close(eyes.sum(-1), torch.ones(2))
    data = e["pe"]
    actual = c["fixation"][0, t]
    chosen = int((actual[0] - 1) * 7 + actual[1] - 1)
    px = M.crop(e["frames"][0, t].expand(49, -1, -1, -1), M.CENTRES)
    rr = c["reward"][0, t + 1]
    ended = c["terminated"][0, t + 1]

    def evaluate(y):
        out = m.outcome
        h = out.features(y, None)
        r = rr.expand(y.shape[0])
        cont = out.cont_logit(h, r)
        return torch.stack([out.reward_logp(h, r), F.logsigmoid(torch.where(ended, -cont, cont))], -1)

    state = [encoder_moment(m, h, t) for h in arms]
    branches = []
    proof = []
    for u, raw in enumerate((px, reduce_resolution(px, F))):
        fine = m.perception.sharp(raw)
        view = M.Percept(data.p[0, t].expand(49, -1, -1), fine, data.v[0, t].expand(49, -1), M.CENTRES)
        current = m.belief.percept_embed(view, e["after_record"][0, t].expand(49, -1, -1))
        token = m.belief.tokens(
            current[:, None], *(c[q][:, s].expand(49, -1) for q in ("reward", "terminated", "action"))
        )
        compared = []
        for mem, hist in zip(state, arms):
            # No two interventions share a mutable carried state.
            out = []
            for begin in range(0, 49, 12):
                group = token[begin : begin + 12]
                carry = M.carry_rows(mem, torch.zeros(len(group), dtype=torch.long))
                y, _ = m.belief(group, carry)
                out.append(evaluate(y[:, 1]))
            pred = torch.cat(out)
            compared.append(pred)
            if not u:
                check = evaluate(hist[0][:, t + 1])
                proof.append((check[0] - pred[chosen]).abs().numpy())
        branches.append(torch.stack(compared))
    outcome = torch.stack(branches)
    assert torch.isfinite(outcome).all()
    return outcome.numpy(), eyes.numpy(), np.stack(proof)


def run(age, n, limit=None):
    p, _ = setup("new", age)
    m, cfg = p.load()
    eye = p.torch.load(p.snap, weights_only=False, map_location="cpu", mmap=True)["fixation_controller"]
    look = make_eye(p, m, eye)
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    out = R / f"route_{age}_{n}"
    out.mkdir(exist_ok=True)
    with p.torch.no_grad():
        for i in np.linspace(0, 143, n, dtype=int)[:limit]:
            dest = out / f"{i:03d}.npz"
            if dest.exists():
                continue
            e = observe(p, m, cfg, int(i))
            t, kind = sample(meta, i)
            arms = [history(p, m, cfg, e, blank) for blank in (False, True)]
            scores, probs, error = map(
                np.array, zip(*(site(p, m, e, int(j), arms, look, 1742 * int(i) + int(j)) for j in t))
            )
            assert error.mean() < 0.005, (i, error.mean(), error.max())
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(
                    f,
                    world=int(i),
                    t=t,
                    mask=kind,
                    score=scores,
                    prob=probs,
                    error=error,
                    version=eye["served_version"],
                )
            dest.with_suffix(".tmp").replace(dest)
            p.note("eyes", i, len(t), error.mean(), error.max())
            del arms, e
            gc.collect()
    assert not p.torch.cuda.is_initialized()


def report(age, n):
    sys.path.insert(0, str(REVIEW))
    from paired import estimate

    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    games = []
    for i in np.linspace(0, 143, n, dtype=int):
        r = dict(np.load(R / f"route_{age}_{n}" / f"{i:03d}.npz"))
        t, mask = sample(meta, i)
        assert int(r["world"]) == i
        np.testing.assert_array_equal(t, r["t"])
        np.testing.assert_array_equal(mask, r["mask"])
        games.append(dict(**r, ids=np.full(len(t), i)))
    q = {k: np.concatenate([z[k] for z in games]) for k in ("ids", "score", "prob", "mask", "error", "t")}
    assert len(set(int(x["version"]) for x in games)) == 1
    val = q["score"].astype(float)
    p = q["prob"].astype(float)
    p /= p.sum(-1, keepdims=True)
    y = p[:, 0]
    direct = p[:, 1]
    u = 1.0 / 49.0
    gap = lambda x: (x * y).sum(-1)
    out = dict(
        age=age,
        worlds=n,
        served=int(games[0]["version"]),
        sites=len(y),
        first="own",
        second="no external history",
        replay_mean=q["error"].mean((0, 1)),
        replay_max=q["error"].max((0, 1)),
    )
    for j, k in enumerate(("uniform", "changed", "hit", "end")):
        take = q["mask"][:, j]
        world = q["ids"][take]
        if len(np.unique(world)) < 4:
            continue
        data = out[k] = dict(n=len(world), maps=len(np.unique(world)))
        obs = {
            "tv": np.abs(y - direct).sum(-1) * 0.5,
            "top_change": (y.argmax(-1) != direct.argmax(-1)).astype(float),
            "effective": np.exp(-(y * np.log(y.clip(min=1.0e-30))).sum(-1)),
        }
        for name, s in [("joint", val.sum(-1)), ("reward", val[..., 0]), ("cont", val[..., 1])]:
            # resolution x process supplying the conditional prediction
            real, silent, low = s[:, 0, 0], s[:, 0, 1], s[:, 1, 0]
            terms = dict(
                advantage=((y - u) * real).sum(-1),
                through_eye=((y - direct) * real).sum(-1),
                through_predictor=gap(real - silent),
                memory_total=gap(real) - (silent * direct).sum(-1),
                acuity=gap(real - low),
                lift_from_acuity=((y - u) * (real - low)).sum(-1),
                upper=real.max(-1) - real.mean(-1),
                nll=-gap(real),
            )
            np.testing.assert_allclose(
                terms["memory_total"], terms["through_eye"] + ((real - silent) * direct).sum(-1), atol=2.0e-6
            )
            # Second path order: access to the predictor's own past is removed last.
            terms["through_eye_empty"] = ((y - direct) * silent).sum(-1)
            terms["through_eye_average"] = (terms["through_eye"] + terms["through_eye_empty"]) * 0.5
            obs.update({name + "_" + key: v for key, v in terms.items()})
        data.update(dict(zip(obs, estimate([v[take] for v in obs.values()], world))))
        print(
            k,
            data["n"],
            "TV, change, advantage, via eye, memory, acuity",
            *[
                round(data[x][0], 6)
                for x in (
                    "tv",
                    "top_change",
                    "joint_advantage",
                    "joint_through_eye",
                    "joint_memory_total",
                    "joint_acuity",
                )
            ],
        )
    (D / f"route_{age}_{n}.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


if __name__ == "__main__":
    (run if sys.argv[1] == "score" else report)(*map(int, sys.argv[2:]))
