"""Same observed choices, same realized rewards until the decision, another consistently requested destination."""

import copy
import json
import sys
import numpy as np
import torch
from maze_cpu import R, D, EX, J, DATA, net, note
from route_probe import telemetry
from cue_design import data, PICK, Z


def episode(i, model, cfg, goal, rewards):
    g, j = int(Z["g"][i]), int(Z["j"][i])
    episode = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    saved = DATA.episode_fields(episode)
    assert saved["episode_id"] == episode.key and saved["split"] == "probe"
    _, _, _, _, rgb = data(i)
    original = DATA.gather

    def gather(*args, **kw):
        c = original(*args, **kw)
        c["felt"][0, :, -3:] = rgb[goal]
        c["reward"][0] = rewards
        return c

    DATA.gather = gather
    try:
        w, store = J.life(model, cfg, [episode], [1, g, j])
    finally:
        DATA.gather = original
    DATA.shard.cache_clear()
    store.rekey(model.denoiser.place.fields, store.t)
    return w, store


def probe(model, cfg, w, st, agent, m, labels, locations, a):
    win = EX.Window(model, cfg, w, st, 0, int(a))
    seen = win.seen
    mem, draw = win.memories(agent, 0, True)
    k, v, bulk = mem
    lane, row, cell, ok = draw
    start = seen.row.flatten()
    assert torch.all((row < start[:, None]) | ~ok)
    ix = np.arange(a, a + 64)
    ti = (row - 8).clamp(min=0)
    src = st.point[0, row, cell]
    o, h = (torch.as_tensor(m[name][ix])[:, None] for name in ("goal", "other"))
    label = torch.as_tensor(labels)[ti, cell]
    pos = torch.as_tensor(locations).float()

    def geo(t):
        return ((src[:, :, :2] - pos[t]).norm(dim=-1) < 0.62) & (src[:, :, 2] > 0.08) & (src[:, :, 3] < 95)

    features = torch.stack(
        [ok, ok & (label == 1 + o), ok & (label == 1 + h), ok & geo(o), ok & geo(h)], -1
    ).float()
    given = features.sum(1)
    mo = agent.motor
    mo.remember = lambda *x, **kwargs: mem
    asked = []
    try:
        out = mo(agent.fields, st, seen, asked=asked)
    finally:
        del mo.remember
    measured = telemetry(asked[:-1], k, torch.nn.functional.pad(features, (0, 0, 1, 0)))
    return out[0][0].numpy(), measured, given.numpy()


@torch.no_grad()
def main():
    epoch = int(sys.argv[1])
    model, cfg, agent = net(epoch)
    letters = json.loads((D / "legal.json").read_text())
    plan = np.load(D / "legal.npz")
    for t, i in enumerate(PICK):
        i = int(i)
        focus = letters[str(i)]
        if not focus["second"]:
            continue
        m, windows, ids, xy, colors = data(i)
        cue = plan[f"{i}_sequence"].astype(int)
        reward = plan[f"{i}_rewards"]
        first, stop = focus["start"], focus["end"]
        target = np.zeros(1000, bool)
        target[first:stop] = True
        target &= (cue[:-1] == m["other"]) & m["eligible"]
        w = st = None
        n = 0
        for a in windows:
            dest = R / f"legal{epoch}_{i}_{a}.npz"
            ix = np.arange(a, a + 64)
            eligible = target[ix] & (ix >= a + 8)
            if not eligible.any():
                continue
            n += int(np.sum(eligible & m["choice"][ix]))
            if dest.exists():
                continue
            if w is None:
                w, st = episode(i, model, cfg, cue, reward)
            x, attention, given = probe(model, cfg, w, st, agent, m, ids, xy, int(a))
            base = np.load(R / f"probe{epoch}_{i}_{a}.npz")
            np.testing.assert_allclose(given[:, :5], base["eligible_count"][:, :5], rtol=0, atol=0)
            prior = ix < first
            if prior.any():
                v = base["own"]
                torch.testing.assert_close(
                    torch.as_tensor(x[prior]), torch.as_tensor(v[prior]), atol=0.002, rtol=0.001
                )
            np.testing.assert_array_equal(w["c"]["reward"][0, :stop], np.r_[0, Z["reward"][i]][:stop])
            with dest.with_suffix(".part").open("wb") as tmp:
                np.savez_compressed(
                    tmp,
                    alt=x,
                    attention=attention,
                    valid=eligible,
                    strict=eligible & m["choice"][ix],
                    steps=ix - first,
                )
            dest.with_suffix(".part").replace(dest)
            note(
                epoch,
                i,
                a,
                int(eligible.sum()),
                "before valid",
                prior.sum(),
                "matches",
                int((x[eligible].argmax(1) == m["altcmd"][ix][eligible]).sum()),
            )
        assert n == focus["count"]
        del st, w
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
