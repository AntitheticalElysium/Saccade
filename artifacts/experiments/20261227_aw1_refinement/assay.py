"""Hold a trained motor fixed. Reacquire and re-encode each possible current observation.

Independent TRAIN and DEV episodes. Diagnostic access to the demonstrated
command occurs after all 49 counterfactual decisions have been computed.
"""

from context import M, MO, D, E, TR, GR, F, np, torch, DIR, save
import sys, time, dataclasses
from lessons import controlled
import stage, panel, labels as pilot


def degraded(rgb):
    n = rgb.shape[-1]
    x = rgb.reshape(-1, 3, 7, 3, 7, n).permute(0, 1, 3, 5, 2, 4).reshape(-1, n, 7, 7).float()
    y = F.adaptive_avg_pool2d(x, 3).round()
    z = F.interpolate(y, size=(7, 7), mode="bilinear", align_corners=False)
    return z.reshape(-1, 3, 3, n, 7, 7).permute(0, 1, 4, 2, 5, 3).reshape_as(rgb).round().to(rgb.dtype)


def selected(cfg, part, limit):
    assert part in ("train", "dev")
    eps = [e for e in D.load_split(cfg)[part] if not e.world and e.T >= 64]
    rng = np.random.default_rng(88269 if part == "train" else 97031)
    pool = []
    for i in rng.permutation(len(eps)):
        e = eps[i]
        valid = controlled(e)
        cuts = min(2, e.T // 64)
        cases = []
        for k in range(cuts):
            t = k * 64 + 12
            can = np.flatnonzero(valid[t : (k + 1) * 64]) + t
            if len(can):
                cases.append(int(rng.choice(can)))
        if cases:
            # No later observation is needed. The last screenshot alone
            # does not need its following command or next reward.
            pool.append((e, dataclasses.replace(e, T=cuts * 64 - 1), cases))
        if len(pool) == limit:
            break
    assert len(pool) == limit and len({v[0].key for v in pool}) == len(pool)
    return pool


def extract(m, cfg, episode, number, cases):
    # The shared helper records the unmodified block boundary inputs
    # before every Mamba invocation and the spatial record after sensing.
    obs, st, states, rec = pilot.observation(m, cfg, episode, number, [(0, t) for t in cases])
    if obs["P"].p.device.type == "cpu":
        obs["record"] = obs["record"].float()
    assert set(cases) == set(rec)
    return obs, st, states, rec


def sweep(m, cfg, mo, tape, t, check=0):
    dev = next(m.parameters()).device
    f = m.denoiser.place.fields
    obs, st, states, rec = tape
    c = obs["c"]
    a = t // 64 * 64
    j = t - a
    assert 12 <= j < 64
    seen = E.Window(m, cfg, obs, st, 0, a).seen
    # The query at t may draw only from positions strictly before t.
    bank = mo.remember(f, st, seen, draw=torch.Generator(dev).manual_seed(a))
    lane, row, cell, ok = mo.drawn
    assert (row[j][ok[j]] < t + 8).all() and not any(bool(seen.there[n].any()) for n in f.NEXT)
    full = mo.decide(f, seen, bank)
    prior = mo.decide(f, pilot.slice_seen(seen, slice(0, j)), tuple(z[:j] for z in bank))
    loc = pilot.slice_seen(seen, slice(j, j + 1))
    tiny = tuple(z[j : j + 1].clone() for z in bank)
    first = mo.prepare(f, loc, tiny, prior.memory)
    # The default readout is offered the intent, never the current glimpse.
    # Its prior is computed entirely before looking. The masked training
    # protocol is also checked afterwards by exact common-batch replay.
    features, dm, src, carry = pilot.before(m, cfg, tape, None, t, a)
    population = first[0][0, 0].float().clone()
    plan = population[0]
    choice = mo.out(mo.norm(first[0][0, 0, 0])).float().softmax(-1)
    ref = full.logits[0, j].clone()
    pdrift = float((plan - full.plan[0, j, 0]).abs().max())
    del seen, bank, full
    p = obs["P"]
    coord = M.CENTRES.to(dev)
    old = c["fixation"][0, t]
    index = int((old[0] - 1) * 7 + old[1] - 1)
    raw = M.crop(c["frames"][:, t].expand(49, -1, -1, -1), coord)
    batches = [raw, degraded(raw)]
    logits = []
    under = 0.0
    pre = 0.0
    body_err = 0.0
    # Zero is only a placeholder in an action token. The posterior is the
    # output at the *preceding* percept token. A second placeholder is a
    # defense against accidental leakage from future tokens.
    for num, rgb in enumerate(batches):
        sharp = m.perception.sharp(rgb)
        pe = M.Percept(p.p[0, t].expand(49, -1, -1), sharp, p.v[0, t].expand(49, -1), coord)
        embed = m.belief.percept_embed(pe, rec[t].expand(49, -1, -1))

        def posterior(dummy):
            token = m.belief.tokens(
                embed[:, None],
                *(c[n][:, t : t + 1].expand(49, -1) for n in ("reward", "terminated")),
                torch.full((49, 1), dummy, device=dev, dtype=torch.long),
            )
            body, _ = m.belief(token, M.carry_rows(carry, torch.zeros(49, device=dev, dtype=torch.long)))
            return body[:, :1].float()

        latest = posterior(0)
        if check and num == 0:
            torch.testing.assert_close(latest, posterior(14), atol=1e-5, rtol=1e-5)
        replica = MO.Seen(**MO.each(loc.__dict__, lambda x: x.expand(49, *x.shape[1:])))
        replica.after = latest
        replica.layers = pilot.current_layers(m, loc, coord, sharp, src[1], j + 8)
        oldstates = MO.each(prior.memory, lambda z: z.expand(49, *z.shape[1:]))
        offered = tuple(z.expand(49, *z.shape[1:]) for z in tiny)
        # Explicit preparation then pure refinement, before scores are read.
        proposals = MO.each(first, lambda z: z.expand(49, *z.shape[1:]))
        last, _ = mo.complete(f, replica, offered, proposals, oldstates)
        guess = proposals[0][:, 0, 0]
        final = mo.out(mo.norm(guess + mo.correct(last[:, 0, 0]))).float()
        if num == 0:
            body_err = float((latest[index] - loc.after[0]).square().mean().sqrt())
            for (ka, va, _), (kb, vb, _) in zip(replica.layers, loc.layers):
                for z, w in [(ka, kb), (va, vb)]:
                    under = max(under, float((z[index].float() - w[0].float()).square().mean().sqrt()))
        if check:
            direct = mo.decide(f, replica, offered, oldstates)
            # Same batch layout verifies exact invariance across locations.
            torch.testing.assert_close(direct.plan, direct.plan[:1].expand_as(direct.plan), atol=1e-5, rtol=1e-5)
            pre = max(pre, float((direct.logits[:, 0] - final).abs().max()))
        logits.append(final)
    score = torch.stack(logits)
    err = float((ref - score[0, index]).abs().max())
    mismatch = float(ref.argmax() != score[0, index].argmax())
    # Report numerical differences between full chunk and per-location
    # replay separately from the matched batches used by every contrast.
    assert np.isfinite([err, body_err, pdrift, pre, under]).all()
    assert under < 0.04 and body_err < 0.06 and err < 0.25 and pre < 0.25, (under, body_err, err, pre, pdrift)
    res = dict(
        features=features.half(),
        intent=plan.float(),
        population=population,
        proposal=choice,
        belief=loc.before[0, 0].float(),
        logits=score.float(),
        fix=torch.tensor(index),
        checks=torch.tensor([under, body_err, err, mismatch, pdrift, pre]),
    )
    return {k: y.cpu().numpy() for k, y in res.items()}


def eye(ck, device):
    e = ck["fixation_controller"]
    if not e["served_version"]:
        return lambda x: torch.full(x.shape[:-1], 1 / 49.0, device=device, dtype=torch.float)
    recipe = e["settings"]
    policy = GR.LookHead(len(e["mean"]), recipe["hidden"]).to(device).eval().requires_grad_(False)
    policy.load_state_dict(e["published"])

    def probs(x):
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            return GR.probabilities(
                policy, x.float(), e["mean"].to(device), e["std"].to(device), recipe["temperature"], 1.0
            )

    return probs


def folder(tag, mode):
    dest = DIR / stage.args_valid(tag) / ("looks_" + mode)
    dest.mkdir(exist_ok=True, parents=True)
    return dest


@torch.no_grad()
def run(tag, nt, ne):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.83)
    cfg, m, nets, ck = panel.read(tag)
    mo = nets["carry"]
    mo.entries = cfg["motor"]["entries"]
    assert mo.kind == "carry"
    scorer = eye(ck, "cuda")
    identity = TR.file_sha256(DIR / tag / "actors.pt")
    t0 = time.monotonic()
    for part, size in [("train", nt), ("dev", ne)]:
        root = folder(tag, part)
        pool = selected(cfg, part, size)
        total = 0
        for ix, (e, ep, sites) in enumerate(pool):
            path = root / f"{ix:04d}.npz"
            if path.exists():
                with np.load(path) as z:
                    assert str(z["uid"]) == e.key and str(z["model"]) == identity
                continue
            with TR.autocast(torch.device("cuda"), cfg):
                life = extract(m, cfg, ep, ix, sites)
                rows = [sweep(m, cfg, mo, life, t, ix < 3) for t in sites]
                del life
                items = {k: np.stack([x[k] for x in rows]) for k in rows[0]}
                items["predictive"] = scorer(torch.as_tensor(items["features"], device="cuda")).cpu().numpy()
            items.update(
                label=D.episode_fields(e)["actions_taken"].numpy()[sites], t=sites, uid=e.key, model=identity
            )
            with path.with_suffix(".tmp").open("wb") as u:
                np.savez_compressed(u, **items)
            path.with_suffix(".tmp").replace(path)
            total += len(sites)
            if ix % 10 == 0 or ix == size - 1:
                print(part, ix + 1, size, total, round(time.monotonic() - t0, 2), flush=True)
    print("done", identity)


def inventory():
    cfg = stage.config()
    pools = {}
    report = {}
    for part, n in [("train", 512), ("dev", 256)]:
        pool = selected(cfg, part, n)
        pools[part] = set(e.key for e, _, _ in pool)
        assert not any(e.world for e, _, _ in pool)
        info = report[part] = {}
        for k in [24, 48, 96, 128, 192, 256, 384, 512]:
            if k > n:
                continue
            y = np.concatenate([D.episode_fields(e)["actions_taken"].numpy()[sites] for e, _, sites in pool[:k]])
            info[k] = dict(
                sites=len(y),
                actions=np.bincount(y, minlength=17),
                late=sum(t >= 64 for e, _, sites in pool[:k] for t in sites),
            )
        print(part, n, info[n])
    assert not pools["train"].intersection(pools["dev"])
    save("look_opportunities", report)


if __name__ == "__main__":
    if sys.argv[1] == "count":
        inventory()
    else:
        run(sys.argv[1], *map(int, sys.argv[2:]))
