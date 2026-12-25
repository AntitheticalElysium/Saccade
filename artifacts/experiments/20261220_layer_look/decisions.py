"""Enumerate all 49 physical crop branches. Pre-crop proposals never have access to these tensors."""

import time, sys
from tape import RUN, SEEDS, raw, sites, load, guard, save, torch, np, world, C
from motor import Policy
from fovea import fine


def engines(seeds):
    out = []
    for seed in seeds:
        for part in range(2):
            m = Policy().eval()
            m.load_state_dict(
                torch.load(RUN / f"motor{seed}_{part}.pt", map_location="cpu", weights_only=True)
            )
            out.append(m.requires_grad_(False))
    return out


@torch.no_grad()
def run(smoke):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    m, _ = world()
    seeds = list(SEEDS)[:1] if smoke else list(SEEDS)
    models = engines(seeds)
    pre_check = [np.load(RUN / f"intent{k}.npz")["dev"] for k in seeds]
    rows = sites("dev")
    n = len(rows)
    phy = torch.from_numpy(load("dev", "kv"))
    old = torch.from_numpy(raw("dev", "pre")).float()
    fix = torch.from_numpy(raw("dev", "fix")).long()
    where = (fix[:, 0] - 1) * 7 + fix[:, 1] - 1
    pos = torch.from_numpy(load("dev", "pos"))
    prev = torch.from_numpy(load("dev", "prev"))
    detail = torch.from_numpy(np.load(RUN / "sharp.npy", mmap_mode="c"))
    corr = torch.from_numpy(np.load(RUN / "corrected.npy", mmap_mode="c"))
    factual = torch.from_numpy(raw("dev", "post")).float()
    old_post = torch.zeros(len(seeds), n, 17)
    before = torch.zeros_like(old_post)
    preds = torch.zeros(len(seeds), n, 49, 17)
    senses = torch.zeros_like(preds)
    launch = time.monotonic()
    order = np.arange(n)
    if smoke:
        short = sorted(np.unique(rows[:, 0]), key=lambda e: rows[rows[:, 0] == e, 1].max())[:44]
        order = np.flatnonzero(np.isin(rows[:, 0], short))[:32]
    for start in range(0, len(order), 8):
        if start % 128 == 0:
            guard()
        ix = torch.tensor(order[start : start + 8])
        c = len(ix)
        gen = torch.Generator().manual_seed(31633 + start)
        # Same physical evidence and perturbation for all possible crops. No other selection touches a branch.
        g = 0.875 * detail[ix].float() + 0.125 * torch.randn(c, 1, 9, 64, generator=gen)
        kv = phy[ix]
        crops = C.CENTRES[None].expand(c, -1, -1)
        attention = fine(m.denoiser, kv, g, crops, pos[ix], prev[ix]).half()
        if start == 0:
            selected = 13
            sub = fine(
                m.denoiser,
                kv,
                g[:, selected : selected + 1],
                crops[:, selected : selected + 1],
                pos[ix],
                prev[ix],
                True,
            )
            qerr = float((attention[:, selected].float() - sub[:, 0]).square().mean().sqrt())
            assert qerr < 0.003
            print("independent view", qerr, flush=True)
        # Compare branches to matched pre-look decision and to replaying the single recorded posterior.
        for j, engine in enumerate(models):
            seed_index = j // 2
            state = engine.initial(kv, old[ix])
            before[seed_index, ix] += 0.5 * engine.logits(state)[:, 0].softmax(-1)
            source = state.repeat_interleave(49, dim=0)

            def decide(a, h):
                return (
                    engine.logits(engine.update(source, a.flatten(0, 1), h.flatten(0, 1).float()))[:, 0]
                    .softmax(-1)
                    .reshape(c, 49, 17)
                )

            preds[seed_index, ix] += 0.5 * decide(attention, corr[ix])
            # Fixed-input route check. Replacing the varying posterior by the factual crop's posterior
            # is diagnostic only. It retains some real information and is not deployable.
            senses[seed_index, ix] += 0.5 * decide(attention, factual[ix, None].expand(-1, 49, -1))
            cur = attention[torch.arange(c), where[ix]]
            old_post[seed_index, ix] += 0.5 * engine.logits(engine.update(state, cur, factual[ix]))[
                :, 0
            ].softmax(-1)
        if start % 240 == 0:
            print(start, len(order), round(time.monotonic() - launch, 2), flush=True)
    test = np.stack(pre_check)
    error = float(np.max(np.abs(test[:, order] - before[:, order].numpy())))
    print("prior max", error, flush=True)
    assert error < 1e-5
    check = torch.tensor(order)
    obs = preds[:, check, where[check]]
    tv = 0.5 * (old_post[:, check] - obs).abs().sum(-1)
    print("posterior TV", tv.mean().item(), tv.max().item(), flush=True)
    assert torch.isfinite(obs).all() and tv.mean() < 0.015
    if not smoke:
        assert preds.isfinite().all() and senses.isfinite().all()
        save(
            "replayed",
            dict(
                seconds=time.monotonic() - launch,
                prior_max=error,
                post_tv_mean=float(tv.mean()),
                post_tv_max=float(tv.max()),
                fine_rms=qerr,
                n=n,
            ),
        )
        np.savez(
            RUN / "decisions.npz",
            prior=before.numpy(),
            branch=preds.numpy(),
            fixed=senses.numpy(),
            recorded=old_post.numpy(),
            index=where.numpy(),
        )


if __name__ == "__main__":
    run("smoke" in sys.argv)
