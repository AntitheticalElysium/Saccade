"""Independent closed-loop check in ordinary Craftax Classic, capped at 256 commands.

The simulator makes no decisions. Only the image, sensed displacement,
reward, termination and previous command are passed to Saccade. Counts
are censored at the first death, including that terminal reward.
"""

import os, sys, time
from context import TR, D, torch, np, ACTORS, ROOT, DIR, save
import panel, stage
from play import Player, Sight

H = 256
SEED = 72261227


def simulator(n):
    # JAX is only the environment. Turn off accelerator discovery for it.
    os.environ["JAX_PLATFORMS"] = "cpu"
    cache = stage.ROOT / "classic-cache"
    assert not stage.ROOT.is_symlink()
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert cache.stat().st_uid == os.getuid() and stage.ROOT.stat().st_uid == os.getuid()
    import jax

    jax.config.update("jax_compilation_cache_dir", str(cache))

    sys.path.append(str(ROOT / "artifacts/eda"))
    import replay as RP

    assert RP.ROOT.resolve() == ROOT.resolve()
    env, params, reset, _, image = RP.env_and_render()
    assert jax.default_backend() == "cpu"

    def start(k):
        s = reset(k)[1]
        return s, image(s)

    def advance(k, s, a):
        _, q, r, d, _ = env.step(k, s, a, params)
        return q, image(q), r, d, q.player_position - s.player_position, q.achievements

    return RP, jax, jax.jit(jax.vmap(start)), jax.jit(jax.vmap(advance))


def keys(jax, batch, n):
    u = jax.random.PRNGKey(SEED + batch)
    return jax.random.split(u, (H + 1, n))


def trial(sim, reset_keys, tick_keys, controller=None, logged=None, seed=0, reference=False, verify=False):
    RP, jax, init, tick = sim
    s, rgb = init(reset_keys)
    n = len(reset_keys)
    dev = "cpu" if controller is None else controller.device
    reward = torch.zeros(n, device=dev)
    dead = reward.bool()
    pos = torch.zeros(n, 2, dtype=torch.long, device=dev)
    record = []
    rng = np.random.default_rng(709 + seed)
    start = time.monotonic()
    max_pixel = 0
    ended = np.zeros(n, bool)
    for t, key in enumerate(tick_keys):
        if logged is not None:
            act = logged["a"][:, t]
        elif reference:
            act = rng.integers(17, size=n)
        else:
            with torch.no_grad(), TR.autocast(controller.device, controller.cfg):
                frame = torch.as_tensor(np.array(rgb), device=dev)
                a, h, l, _ = controller.advance(
                    frame, reward, dead, pos, verify=verify and t in (0, 1, 3, 8, 64), sample=True
                )
            assert torch.isfinite(h).all()
            act = a.cpu().numpy()
        if logged is not None:
            frame = np.asarray(rgb)
            for j, z in enumerate(logged["f"]):
                if not ended[j]:
                    max_pixel = max(max_pixel, int(np.abs(frame[j].astype("i") - z[t].astype("i")).max()))
        s, rgb, r, d, motion, ach = tick(key, s, jax.numpy.asarray(act, dtype=jax.numpy.int32))
        reward = torch.as_tensor(np.array(r), dtype=torch.float32, device=dev)
        dead = torch.as_tensor(np.array(d), dtype=torch.bool, device=dev)
        move = np.asarray(motion)
        pos = pos + torch.as_tensor(np.array(move), device=dev)
        if logged is not None:
            ok = ~ended
            np.testing.assert_allclose(np.asarray(r)[ok], logged["r"][ok, t], atol=1e-6)
            np.testing.assert_array_equal(np.asarray(d)[ok], logged["d"][ok, t])
            np.testing.assert_array_equal(move[ok], logged["motion"][ok, t])
        record.append(
            (
                act,
                np.array(r),
                np.array(d),
                move,
                np.asarray(ach),
                l.cpu().numpy() if controller is not None else np.full(n, -1),
                ~ended,
            )
        )
        ended |= np.array(d)
    row = {
        k: np.stack(v, axis=1)
        for k, v in zip(("action", "reward", "done", "move", "ach", "gaze", "valid"), zip(*record))
    }
    row["max_pixel"] = max_pixel
    row["wall"] = time.monotonic() - start
    assert np.isfinite(row["reward"]).all()
    assert not np.any(row["done"][:, :-1] & row["valid"][:, 1:])
    return row


def summarize(t):
    mask = t["valid"]
    ended = t["valid"] & t["done"]
    return dict(
        reward=(t["reward"] * mask).sum(1),
        survival=mask.sum(1),
        died=ended.any(1).astype(float),
        moved=((t["move"] != 0).any(2) & mask).sum(1),
        unlocks=(t["ach"] & mask[..., None]).any(1).sum(1),
        sleep=((t["action"] == 6) & mask).sum(1),
    )


def validate(n, batches=4):
    start = time.monotonic()
    sim = simulator(n)
    rp, jax, init, tick = sim
    cfg = stage.config()
    eps = [e for e in D.load_split(cfg)["dev"] if not e.world and e.T >= 20]
    pick = np.random.default_rng(7122901).permutation(len(eps))[:n]
    batch = [eps[i] for i in pick]
    L = min(80, min(ep.T for ep in batch))
    keys_seq = [rp._slot_keys(ep.shard, ep.slot) for ep in batch]
    rkeys = jax.numpy.stack([x[0] for x in keys_seq])
    s = jax.numpy.stack([x[1][:L] for x in keys_seq], 1)
    values = [D.episode_fields(e) for e in batch]
    inp = {
        k: np.stack([a[f][:L].numpy() for a in values])
        for k, f in zip(("a", "r", "d", "f"), ("actions_taken", "rewards", "terminated", "observations"))
    }
    pos = np.stack([D.position(cfg["memory"]["sensor"], e, np.arange(L + 1)) for e in batch])
    inp["motion"] = np.diff(pos, axis=1)
    result = trial(sim, rkeys, s, logged=inp)
    assert result["max_pixel"] <= 1
    print("exact slots", len(batch), L, result["max_pixel"], round(time.monotonic() - start, 2), flush=True)
    fresh = {}
    for b in range(batches):
        tape = keys(jax, b, n)
        sample = trial(sim, tape[0], tape[1:], reference=True, seed=b)
        fresh[b] = summarize(sample)
        print("random", b, float(fresh[b]["reward"].mean()), round(sample["wall"], 2), flush=True)
    save(
        f"classic_fixture_{n}",
        dict(
            group=n,
            steps=L,
            ids=[e.key for e in batch],
            max_pixel=result["max_pixel"],
            exact=True,
            random=fresh,
            elapsed=time.monotonic() - start,
        ),
    )
    assert not torch.cuda.is_initialized()


def tested(name):
    if name == "matched":
        return [(a, "predictive") for a in ACTORS]
    if name == "feedback":
        return [("carry", mode) for mode in ("image", "belief", "intent")]
    if name == "carry":
        return [("carry", "predictive")]
    raise ValueError(name)


def real(tag, name="matched", batches=1, n=16, chooser=None):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.85)
    cfg, m, nets, ck = panel.read(tag)
    directory = DIR / stage.args_valid(tag)
    base = directory / f"classic_{n}"
    base.mkdir(exist_ok=True)
    checksum = TR.file_sha256(directory / "actors.pt")
    selected = stage.checkpoint(directory / (chooser + ".pt")) if chooser else None
    if selected:
        assert selected["model"] == checksum
    sim = simulator(n)
    tic = time.monotonic()
    for b in range(batches):
        tape = keys(sim[1], b, n)
        for k, channel in tested(name):
            file = base / f"{k}_{channel}_{b}.npz"
            if file.exists():
                with np.load(file) as prev:
                    assert str(prev["parent"]) == checksum
                continue
            gaze = Sight(m, ck, channel, selected)
            body = Player(m, cfg, nets[k], gaze, n, H, seed=3998 + b, entries=8192)
            result = trial(sim, tape[0], tape[1:], controller=body, verify=b == 0)
            score = summarize(result)
            checks = np.asarray(body.errors)
            nominal = ck["fixation_controller"]["served_version"]
            with file.with_suffix(".pending").open("wb") as dest:
                np.savez_compressed(
                    dest, **result, control=checks, parent=checksum, version=nominal, chooser=chooser or "", seed=b
                )
            file.with_suffix(".pending").replace(file)
            print(
                name,
                b,
                k,
                channel,
                float(score["reward"].mean()),
                round(time.monotonic() - tic, 2),
                round(torch.cuda.max_memory_allocated() / 2**30, 3),
                flush=True,
            )
            del body, gaze


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "verify":
        validate(*map(int, a[1:]))
    else:
        real(a[0], a[1], int(a[2]), int(a[3]), a[4] if len(a) > 4 else None)
