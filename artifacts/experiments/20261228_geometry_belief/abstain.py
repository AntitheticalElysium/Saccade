"""Same frozen replay, withholding only spatial content from the denoiser throughout."""

from pathlib import Path
import sys, time, json, gc
import torch, numpy as np
from unittest.mock import patch
import segments as F
import world as W, world_extra as WX
from native import TR, SP, M, OUT
from forecast import ORDER
from walk_data import E, ROOT, RUN, TIMES, old_queries
from survey import turn


def loc(s, rows, st):
    # Rows carry old frame, old cell, query frame, query cell.
    u, k, t, a = rows.T
    orig = st.point[0, u + 8, k, :3]
    camera = SP.view(s[0]["position"])[0, t]

    def point(offset):
        z, depth = SP.project(camera, torch.cat([orig[:, :2] + offset, orig[:, 2:]], -1))
        hit = (
            (depth > M.SP.NEAR)
            & (z[:, 0].floor() == torch.tensor(a % 9))
            & (z[:, 1].floor() == torch.tensor(a // 9))
        )
        return hit.numpy()

    m = s[1]
    filing = point(0.0)
    calibrated = point(m.xyz[t + 8, u + 8, :2])
    plain = point((m.archive[t] @ m.keys[0, u, :, None])[..., 0])
    return np.stack([filing, plain, calibrated])


@torch.no_grad()
def one(net, cfg, reader, g, j, kind, fixture, partial=False):
    t, classify = W.panel_pairs(g, j)
    length = 1001
    if partial:
        t = t[:1]
    data = W.collect(net, g, j, kind, length)
    d, c, vis, rec, embed = data
    outputs = {}
    first = ("bare", "guarded") if not partial else ("bare", "guarded")
    for query in first:
        state = W.Shift("bare", d, length) if query == "bare" else WX.Checked("guarded", d, length)
        with F.active(), state.install(net):
            pre, after, store = TR.live(net, cfg, c, vis, embed, rec, None)
            y = net.outcome.reward_logp(net.outcome.features(pre, None), c["reward"])[0, 1:]
            outputs["prior_" + query] = -y.numpy()
            assert state.at == length
            if query == "bare":
                # Mark every stored record ineligible for this denoiser pass, including the 8 context frames.
                store.rekey(net.denoiser.place.fields, store.t)
                w = dict(c={**c, "world": torch.full_like(c["world"], -1)}, before=pre, P=vis, record=rec)
                base = W.score(net, cfg, reader, w, store, t)
                outputs["scores"] = base
                # All candidates truly empty. Disable every value and alter the address transform to challenge it.
                if partial:
                    store.value.fill_(1)
                    changed = W.score(net, cfg, reader, w, store, t)
                    assert np.array_equal(base, changed)
            else:
                rows = fixture[(fixture[:, 0] == g) & (fixture[:, 1] == j), 2:]
                assert (rows[:, 2] - rows[:, 0] >= 65).all()
                outputs["rows"] = rows
                outputs["hit"] = loc((c, state), rows, store)
                assert torch.equal(store.point[:, 8 : 8 + length], SP.point(c["position"])[:, :, store.slots])
    return dict(t=t, kind=classify[: len(t)], **outputs)


def check(out, g, j, kind):
    p = W.HERE / f"frame-{g}-{j}-{kind}-bare.npz"
    if not p.exists():
        return 0
    with np.load(p) as b:
        assert np.array_equal(out["t"], b["t"][: len(out["t"])])
        assert np.array_equal(out["scores"][..., 4], b["scores"][: len(out["t"]), :, 4])
        err = float(np.max(abs(out["prior_bare"] - b["prior"])))
        assert err < 1e-5, err
        return err


def run(smoke=False):
    net, cfg, info = W.network(2)
    reader = W.rgb()
    fixture = old_queries()
    tic = time.monotonic()
    for g, j in ORDER:
        for kind in ("poor", "clean"):
            dest = W.HERE / f"off-{g}-{j}-{kind}.npz"
            if dest.exists() and not smoke:
                continue
            observed = one(net, cfg, reader, g, j, kind, fixture, smoke)
            e = check(observed, g, j, kind)
            if not smoke:
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez(f, **observed)
                dest.with_suffix(".part").replace(dest)
            print(
                g,
                j,
                kind,
                round(time.monotonic() - tic, 2),
                round(e, 8),
                observed["hit"].mean(1).round(3),
                flush=True,
            )
            W.D.shard.cache_clear()
            gc.collect()
        if smoke:
            return


if __name__ == "__main__":
    run("smoke" in sys.argv)
