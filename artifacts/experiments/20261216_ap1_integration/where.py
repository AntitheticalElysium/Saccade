"""Where does the first movement divergence happen? Evaluate the same risk sets in the engine.
Replaying from stored half precision is checked against every original movement before substitution.
"""

from .common import Data, OLD, np, torch, measure, prior, dump
from .path_stats import load_parts, through, same
from .dream import rng


@torch.no_grad()
def main():
    d = Data()
    z = load_parts("dream", 24)
    s = np.load(OLD / "stochastic.npz")
    actions = z["action"]
    ep = z["ids"]
    n = len(ep)
    base = d.starts[ep] + z["offset"]
    ids = base[:, None] + 95 + np.arange(15)
    pos = d.l["s_pos"].astype(int)
    mv = (actions > 0) & (actions <= 4)
    target = pos[ids] + np.array([[0, 0], [0, -1], [0, 1], [-1, 0], [1, 0]])[np.where(mv, actions, 0)]
    dest = 31 + ((target - pos[ids]) @ [9, 1])
    assert np.array_equal(z["target"], pos[ids + 1] - pos[ids])
    prev = pos[base[:, None] + np.arange(96)]
    diff = target[:, :, None] - prev[:, None]
    seen = (np.abs(diff) <= [3, 4]).all(-1)
    last = np.where(seen, np.arange(96), -1).max(-1)
    old = last.clip(min=0)
    index = (31 + np.take_along_axis(diff, old[:, :, None, None], axis=2)[:, :, 0] @ [9, 1]).clip(0, 62)
    terr = d.l["s_view"].reshape(-1, 63)
    same_ground = terr[base[:, None] + old, index] == terr[ids, dest]
    ever = np.zeros_like(seen[:, :, 0])
    for i in range(n):
        ever[i] = (np.abs(target[i, :, None] - pos[d.starts[ep[i]] : base[i] + 96]) <= [3, 4]).all(-1).any(-1)
    ref = s["step"][:, 1:]
    end = s["end"][:, 1:]
    factual = z["target"]
    live = through(z["sample_death"])
    drift = ~same(factual, z["sample_step"])
    first = through(drift) & drift
    ff = ~same(ref, factual[:, None])
    possible = through(end) & through(ff)
    simfirst = possible & ff
    valid = (possible & same(ref, z["sample_step"][:, None])).any(1)
    assert (first & ~mv).sum() == 0
    prior_seen = last >= 0
    info = {}
    for label, mask in [
        ("fresh", ~prior_seen),
        ("never", ~ever),
        ("changed", prior_seen & ~same_ground),
        ("stable_recent", same_ground & (last >= 88)),
        ("stable_old", same_ground & (last < 88) & prior_seen),
    ]:
        missed = first & mask
        info[label] = dict(
            count=int(missed.sum()),
            outside64=int((missed & ~valid).sum()),
            excess=measure(ep, (missed & live).any(1), y=(simfirst & mask[:, None]).any(2).mean(1)),
        )
    known = (~(mv & ~prior_seen).any(1)) & mv.any(1)
    info["known_paths"] = measure(ep, (first & live).any(1), known, simfirst.any(2).mean(1))
    info["unknown_paths"] = measure(ep, (first & live).any(1), ~known & mv.any(1), simfirst.any(2).mean(1))
    # all competing engine draws
    simpair = np.stack(
        [
            (~same(ref, np.roll(ref, h, axis=1)) & through(end) & np.roll(through(end), h, axis=1))
            .any(2)
            .mean(1)
            for h in range(1, 64)
        ]
    ).mean(0)
    info["vs_independent"] = measure(
        ep, (~same(ref, z["sample_step"][:, None]) & through(end) & live[:, None]).any(2).mean(1), y=simpair
    )
    h = prior()
    u = torch.stack(
        [
            torch.cat(
                [
                    torch.rand(8, generator=rng(303000 + start * 1000 + t * 10), dtype=torch.float64)
                    for start in range(0, n, 8)
                ]
            )
            for t in range(15)
        ],
        1,
    )

    def stack(p, b):
        return torch.tensor(np.concatenate((z[b][:, None], z[p][:, :-1]), axis=1), dtype=torch.float32)

    p, v = stack("sample_p", "before"), stack("sample_v", "light")
    a, b = stack("factual", "before"), stack("v", "light")

    def choose(x, y):
        return (
            h.sample(x.flatten(0, 1), y.flatten(0, 1), torch.tensor(actions.flatten()), u.flatten())[0]
            .view(n, 15, 2)
            .numpy()
        )

    raw = choose(p, v)
    swapped = p.clone()
    swapped[np.arange(n)[:, None], np.arange(15), dest] = a[np.arange(n)[:, None], np.arange(15), dest]
    test = choose(swapped, v)
    control = p.clone()
    opposite = 62 - dest
    control[np.arange(n)[:, None], np.arange(15), opposite] = a[
        np.arange(n)[:, None], np.arange(15), opposite
    ]
    info["replay_diff"] = int((~same(raw, z["sample_step"])).sum())
    info["real_replay_diff"] = int((~same(choose(a, b), z["sample_real"])).sum())
    risk = mv & through(drift) & same(raw, z["sample_step"])
    for label, pred in [("destination", test), ("opposite", choose(control, v)), ("factual", choose(a, b))]:
        ok = same(pred, factual)
        info[label] = dict(
            rescue=measure(ep, ok, first & risk),
            unmatched_rescue=measure(ep, ok, first & risk & ~valid),
            spoil=measure(ep, ~ok, risk & ~first),
        )
    dump("where", info)
    print(info)


if __name__ == "__main__":
    main()
