"""Same decoder on the real before, real after and generated after. Forward-check creatures on central ground."""

from .base import C, OUT, measure, np, torch, save, write, output
from .creatures import classifier, decode


@torch.no_grad()
def visible():
    d = C.Data()
    x = np.load(OUT / "one.npz")
    ep, t = x["ep"], x["t"]
    ix = d.starts[ep] + t
    indexes = np.unique(np.r_[ix - 1, ix])
    reader = classifier()
    m, cfg, ctl = C.make()
    cells = []
    for i in range(0, len(indexes), 256):
        k = indexes[i : i + 256]
        ei = np.searchsorted(d.starts, k, side="right") - 1
        ts = k - d.starts[ei]
        # No crop or action is needed for the periphery.
        fr = torch.stack([C.D.episode_fields(d.ep[a])["observations"][b] for a, b in zip(ei, ts)])
        p, v = m.perception.periphery(fr)
        cells.append(decode(reader, p.half().numpy(), v.half().numpy()).astype("f2"))
        if i % 8192 == 0:
            output("encode", i)
    z = np.concatenate(cells)
    old = z[np.searchsorted(indexes, ix - 1)]
    real = z[np.searchsorted(indexes, ix)]
    gen = np.load(C.W / "s1/results.samples.npz")
    predicted = decode(reader, gen["generated_p"], gen["generated_v"])
    np.testing.assert_array_equal(predicted.argmax(-1), x["pred"])
    save(
        "matched",
        old=old.argmax(-1).astype("i1"),
        true=real.argmax(-1).astype("i1"),
        real_probs=real,
        pred=predicted.astype("f2"),
        light=d.l["s_light"][ix],
        a=d.l["t_action"][ix - ep - 1],
    )
    output("real control")


def report():
    old = np.load(OUT / "one.npz")
    z = np.load(OUT / "matched.npz")
    ep = old["ep"]
    delta = old["delta"]
    grid = old["old"]
    true = old["true"]
    real = z["true"]
    pred = old["pred"]
    result = {}
    for k, label in enumerate(C.G.KINDS, 1):
        hit = grid == k
        one = hit.sum(1) == 1
        shifted = C.Q.OFF[hit.argmax(1)] - delta
        dist = np.abs(C.Q.OFF[None] - shifted[:, None]).sum(-1)
        interior = (np.abs(shifted) <= [2, 3]).all(-1)
        panel = one & interior
        packed = (z["old"] == k).sum(1) == 1
        visible = (hit & (z["old"] == k)).any(1)
        known = panel & packed & visible
        a = real == k
        b = pred == k
        matched = known & ((true == k) & (dist <= 1)).any(1)

        def contrast(sel):
            stats = {}
            for subgroup, condition in [
                ("near", dist <= 1),
                ("same", dist == 0),
                ("moved", dist == 1),
                ("outside", dist > 1),
                ("any", dist >= 0),
            ]:
                stats[subgroup] = measure(ep, (b & condition).any(1), sel, (a & condition).any(1))
            stats["expected_count"] = measure(
                ep,
                (z["pred"][..., k] * (dist <= 1)).sum(1, dtype="f"),
                sel,
                (z["real_probs"][..., k] * (dist <= 1)).sum(1, dtype="f"),
            )
            return stats

        stats = dict(
            all_count=measure(ep, b.sum(1), y=a.sum(1)),
            all=contrast(panel),
            seen=contrast(known),
            day=contrast(known & (z["light"] >= 0.5)),
            night=contrast(known & (z["light"] < 0.5)),
            no_shift=contrast(known & ~delta.any(1)),
            shift=contrast(known & delta.any(1)),
            stayed=contrast(matched & ((true == k) & (dist == 0)).any(1)),
            moved=contrast(matched & ((true == k) & (dist == 1)).any(1)),
        )
        for key in ["seen", "day", "night", "no_shift", "shift", "stayed", "moved"]:
            r = stats[key]["near"]
            if r and r["ci95"]:
                print(label, key, r["n"], np.round([r["mean"], r["reference"], *r["ci95"]], 4))
        result[label] = stats
    write("matched", result)


if __name__ == "__main__":
    if not (OUT / "matched.npz").exists():
        visible()
    report()
