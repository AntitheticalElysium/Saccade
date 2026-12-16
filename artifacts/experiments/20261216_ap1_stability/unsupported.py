"""Unsupported live first steps. Distinguish predicted terrain, occupancy, action prior and its sampling."""

from .base import A, C, OUT, parts, torch, np, write, measure
from .creatures import classifier
from craftax.craftax_classic.constants import BlockType, SOLID_BLOCKS


@torch.no_grad()
def main():
    d = C.Data()
    x = A.load_parts("dream", 24)
    k = np.load(OUT / "kinds.npz")
    ep = x["ids"]
    g = parts("game")
    sample = x["sample_step"]
    ref = g["move"][:, 0, 1:]
    truth = x["target"]
    n = len(ep)
    game_match = A.same(ref, truth[:, None])
    support = A.through(~game_match) & A.through(g["dead"][:, 0, 1:])
    hits = (A.same(ref, sample[:, None]) & support).sum(1)
    dirs = (x["action"] >= 1) & (x["action"] <= 4)
    cell = np.where(dirs, np.array([31, 30, 32, 22, 40])[np.minimum(4, x["action"])], 31)
    idx = np.arange(n)[:, None]
    step = np.arange(15)[None]
    clock = d.starts[ep, None] + x["offset"][:, None] + 95 + step
    terrain = d.l["s_view"][clock].reshape(n, 15, 63)[idx, step, cell]
    sleep = d.l["s_sleep"][clock].astype(bool)

    def previous(a, start):
        return torch.tensor(np.concatenate([x[start][:, None], x[a][:, :-1]], axis=1), dtype=torch.float32)

    p = previous("sample_p", "before")
    v = previous("sample_v", "light")
    r = previous("factual", "before")
    light = previous("v", "light")
    label = np.concatenate([k["previous"][:, None], k["sample"][:, :-1]], 1)[idx, step, cell]
    factual = np.concatenate([k["previous"][:, None], k["truth"][:, :-1]], 1)[idx, step, cell]
    reader = classifier()

    def land(p, v):
        logits = reader(torch.cat([p[idx, step, cell], v], -1))["terr"].softmax(-1)
        return logits.argmax(-1).numpy(), logits.max(-1).values.numpy()

    estimate, conf = land(p, v)
    real, _ = land(r, light)

    def solid(a):
        return np.isin(a, np.r_[np.asarray(SOLID_BLOCKS), BlockType.OUT_OF_BOUNDS.value])

    miss = ~A.same(sample, truth)
    risk = A.through(miss) & A.through(x["sample_death"]) & dirs
    outside = risk & miss & (hits == 0)
    assert outside.sum() == 39
    prior = C.prior()

    def actual(a, b):
        acts = torch.tensor(x["action"]).long()
        lp = prior(a.flatten(0, 1), b.flatten(0, 1), acts.flatten())
        labels = prior.index(torch.tensor(truth).flatten(0, 1))
        return lp.exp()[np.arange(n * 15), labels].view(n, 15).numpy()

    q = actual(p, v)
    assert np.allclose(q, x["sample_prob"], atol=0.008)
    command = truth.any(-1)
    occ = (label > 0) & (label < 4)
    person = (factual > 0) & (factual < 4)
    stable = ~occ & ~person & ~sleep
    terrain_match = (~solid(estimate)) == command
    faithful = (~solid(real)) == command
    swap = p.clone()
    swap[idx, step, cell] = r[idx, step, cell]
    updated = actual(swap, v)
    true = actual(r, light)
    ages = np.arange(96)
    origin = clock[:, 0, None] + ages - 95
    dest = d.l["s_pos"][clock].astype(int) + C.Q.OFF[cell]
    visible = (np.abs(d.l["s_pos"][origin][:, None].astype(int) - dest[:, :, None]) <= [3, 4]).all(-1)
    fresh = ~visible.any(-1)
    tag = {}
    for title, sel in [
        ("risk", risk),
        ("live_miss", risk & miss),
        ("unsupported", outside),
        ("clear_awake", outside & stable),
        ("seen", outside & stable & ~fresh),
        ("unseen", outside & stable & fresh),
        ("inconsistent_ground", outside & stable & ~terrain_match),
        ("consistent_ground", outside & stable & terrain_match),
        ("mode_wrong", outside & (q < 0.5)),
    ]:
        tag[title] = dict(
            n=int(sel.sum()),
            blocked=int((sel & ~command).sum()),
            occupied=int((sel & person).sum()),
            asleep=int((sel & sleep).sum()),
            read_real_agrees=int((sel & faithful).sum()),
            read_scene_agrees=int((sel & terrain_match).sum()),
            support_under32=int((sel & (support.sum(1) < 32)).sum()),
            high_conflicting=int((sel & ~terrain_match & (conf >= 0.9)).sum()),
            minority_sample=int((sel & (q >= 0.5)).sum()),
            mean_probability=measure(ep, q, sel),
            truth_probability=measure(ep, true, sel),
            sub_probability=measure(ep, updated, sel),
            majority_fixed=int((sel & (q < 0.5) & (updated >= 0.5)).sum()),
        )
        z = tag[title]
        print(
            title,
            [
                z[k]
                for k in (
                    "n",
                    "asleep",
                    "occupied",
                    "read_scene_agrees",
                    "minority_sample",
                    "high_conflicting",
                )
            ],
        )
    stats = np.stack(
        [
            ep[idx].repeat(15, 1),
            clock,
            terrain,
            real,
            estimate,
            conf,
            label,
            person,
            sleep,
            q,
            updated,
            true,
            command,
            support.sum(1),
        ],
        axis=-1,
    )
    write(
        "unmatched",
        dict(
            groups=tag,
            columns=[
                "ep",
                "frame_index",
                "terrain",
                "real_decode",
                "imagined_decode",
                "confidence",
                "kind",
                "occupied",
                "sleep",
                "prob",
                "substitute",
                "true",
                "moved",
                "support",
            ],
            rows=stats[outside],
        ),
    )


if __name__ == "__main__":
    main()
