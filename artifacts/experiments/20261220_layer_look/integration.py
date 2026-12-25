"""A literal pre-intention, trained eye, real crop and corrected decision at the same moment."""

import torch, numpy as np
from tape import world, RUN, C, GR, packet, sites, raw, M, D, save
from fovea import fine
from tokens import Eye
from posterior import recurrent
from decisions import engines


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    seed = 9217
    head = Eye("intent")
    fit = torch.load(RUN / f"intent{seed}_head.pt", map_location="cpu", weights_only=True)
    head.load_state_dict(fit["model"])
    m, _ = world()
    net = engines([seed])
    z = torch.load(RUN / "raw_dev.pt", map_location="cpu", weights_only=True)
    # Identify these rows by the same predeclared order as physical extraction.
    rows = sites("dev")
    eps = sorted(np.unique(rows[:, 0]), key=lambda i: rows[rows[:, 0] == i, 1].max())
    ix = np.concatenate([np.flatnonzero(rows[:, 0] == e) for e in eps[:8]])[: len(z[0])]
    assert np.array_equal(z[3][:, 0].numpy(), raw("dev", "pre")[ix])
    # Motor proposals take part inside each world layer. Only physical rows, no current fovea.
    acc = [a.body.first[None] + a.before(z[3][:, 0]) for a in net]

    def before(i, worldq, kv):
        for j, engine in enumerate(net):
            acc[j] = engine.body.blocks[i](acc[j], kv, worldq)

    h, lists = packet(m, z, before)
    acc = [a.body.end(t) for a, t in zip(net, acc)]
    err = []
    for a, s in zip(net, acc):
        expected = a.initial(lists, z[3][:, 0])
        err.append(float((s - expected).abs().max()))
    assert max(err) < 0.0002
    suggestion = torch.stack([n.logits(s)[:, 0].softmax(1) for n, s in zip(net, acc)]).mean(0)
    # Reuse the same current keys as the world. A query for the look advances through each layer once.
    state = head.token.first[None] + head.plan(suggestion)
    for j, block in enumerate(head.token.blocks):
        state = block(state, lists[:, j])
    features = (GR.take_windows(h, C.WIN) - fit["mean"]) / fit["std"]
    eye = head.finish(features, head.token.end(state))
    torch.testing.assert_close(eye, head(features, lists, suggestion), rtol=1e-5, atol=1e-5)
    prob = (eye.sum(-1) / 0.125).softmax(-1)
    choice = torch.multinomial(prob, 1, generator=torch.Generator().manual_seed(291))
    # Commit only one post-look branch. Test its dependence on the evidence without ever exposing the action.
    ids = torch.arange(len(ix))
    g = torch.tensor(np.load(RUN / "sharp.npy", mmap_mode="r")[ix]).float()
    b = torch.tensor(np.load(RUN / "corrected.npy", mmap_mode="r")[ix]).float()

    def decide(win):
        pos = C.CENTRES[win]
        actual = g[ids[:, None], win]
        noisy = M.context_noise((actual,), 0.875, torch.Generator().manual_seed(334))[0]
        k = fine(m.denoiser, lists, noisy, pos, z[-2][:, 0], z[-1][:, 0], True)
        bc = b[ids, win[:, 0]]
        result = [a.logits(a.update(s, k[:, 0], bc))[:, 0].softmax(-1) for a, s in zip(net, acc)]
        return torch.stack(result).mean(0)

    y = decide(choice)
    other = decide((choice + 22) % 49)
    assert not torch.equal(y, other)
    # Here the corrected branch's factual sequence contains the target action and later observations.
    # Replace the entire forbidden suffix, beginning with the replaced observation, at a fixed prefix.
    rg = torch.Generator().manual_seed(123)
    seq = torch.randn(2, 40, 256, generator=rg)
    cand = torch.randn(2, 4, 256, generator=rg)
    i = torch.arange(2)
    t = torch.tensor([18, 24])
    _, ref = recurrent(m.belief, seq, cand, i, t)
    for j in range(2):
        seq[j, t[j] :] = torch.randn(seq[j, t[j] :].shape, generator=rg)
    _, out = recurrent(m.belief, seq, cand, i, t)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    # Actual archived raw images match the selected acquired evidence at the checked locations.
    episodes = D.load_split(m.cfg)["dev"]
    frames = torch.tensor(np.stack([D.frames_of(episodes[e], t, t)[0] for e, t in rows[ix, :2]]))
    actual = m.perception.sharp(M.crop(frames, C.CENTRES[choice[:, 0]]))
    sharp = float((actual - g[ids, choice[:, 0]]).square().mean().sqrt())
    assert sharp < 0.001
    p = torch.tensor(np.load(RUN / f"intent{seed}.npz")["dev"][ix])
    x = torch.tensor(np.load(RUN / f"intent{seed}_scores.npz")["on"][ix])
    stats = dict(
        n=len(ix),
        motor_mask_error=max(err),
        suffix_leak=float((out - ref).abs().max()),
        proposal_cache_error=float((suggestion - p).abs().max()),
        gaze_cache_error=float((x - eye).abs().max()),
        sharp_error=sharp,
        tv_diff=float(0.5 * (y - other).abs().sum(1).mean()),
        action_change=float(0.5 * (y - suggestion).abs().sum(1).mean()),
    )
    print(stats)
    save("integration", stats)


if __name__ == "__main__":
    main()
