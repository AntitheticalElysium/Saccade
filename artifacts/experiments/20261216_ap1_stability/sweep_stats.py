"""Primary readout is potential continuations in the Moore-cross after camera translation."""

from .base import C, OUT, save, parts, measure, np, write
import sys


def report(partial=False):
    s = parts("sweep", None if partial else 50)
    prev = np.load(OUT / "one.npz")
    m = np.load(OUT / "matched.npz")
    d = C.Data()
    ix = s["idx"]
    ep = prev["ep"][ix]
    step = d.starts[ep] + prev["t"][ix]
    delta = prev["delta"][ix]
    label = s["label"]
    pre = prev["old"][ix]
    r = m["true"][ix]
    true = prev["true"][ix]
    cell = (pre == label[:, None]).argmax(1)
    rel = C.Q.OFF[cell] - delta
    dist = abs(C.Q.OFF[None] - rel[:, None]).sum(-1)
    ordinary = label == 0
    nearby = dist <= 1
    match = (true == label[:, None]) & nearby
    tagged = ~ordinary
    survived = match.any(1)
    moved = (match & (dist == 1)).any(1) & ~(match & (dist == 0)).any(1)
    real_active = ((r == label[:, None]) & nearby).any(1)
    visible = (true == 0) & (np.arange(63) != 31)
    a = d.l["s_view"][step].reshape(len(step), 63)
    clear = (np.abs(C.Q.OFF[None] + delta[:, None]) <= [3, 4]).all(2)
    pos = 31 + (C.Q.OFF[None] + delta[:, None]) @ [9, 1]
    old = d.l["s_view"][step - 1].reshape(len(step), 63)
    stable = visible & clear & (a == np.take_along_axis(old, pos.clip(0, 62), 1))
    row = np.arange(len(label))
    arms = [k[:-5] for k in s if k.endswith("_kind")]

    def metrics(name):
        z = s[name + "_kind"]
        kind = z.argmax(-1)
        kind[:, :, 31] = 0
        z[:, :, 31, 1:] = 0
        inferred = kind == label[:, None, None]
        scores = np.take_along_axis(z, label[:, None, None, None], axis=-1)[..., 0].astype(float)
        return dict(
            persist=(inferred & nearby[:, None]).any(-1).mean(1),
            count=(scores * nearby[:, None]).sum(-1).mean(1),
            moved=(inferred & (dist[:, None] == 1)).any(-1).mean(1),
            still=inferred[row, :, np.maximum(0, 31 + rel @ [9, 1]).clip(0, 62)].mean(1),
            exact=(inferred & match[:, None]).any(-1).mean(1),
            terrain=(s[name + "_terr"] == a[:, None]).mean(1),
            mse=s[name + "_mse"][:, :, :63].mean(1),
            hall=((kind > 0) & (true[:, None] == 0)).sum(2).mean(1),
            missing=(~inferred & match[:, None]).sum(2).mean(1),
            entities=(kind > 0).sum(2).mean(1),
        )

    normal = metrics("normal")
    out = {}
    compact = {}
    for arm in arms:
        v = metrics(arm)
        groups = {}
        for group, sub in [("all", tagged), ("controls", ordinary)] + [
            (name, label == i) for i, name in enumerate(C.G.KINDS, 1)
        ]:
            if not sub.any():
                continue
            current = {}
            for key, metric, filter_ in [
                ("local", "persist", sub),
                ("appears", "count", sub),
                ("known", "persist", sub & survived),
                ("day", "persist", sub & (m["light"][ix] >= 0.5)),
                ("night", "persist", sub & (m["light"][ix] < 0.5)),
                ("disappeared", "persist", sub & ~survived),
                ("same", "still", sub),
                ("moved", "moved", sub),
                ("exact", "exact", sub & survived),
                ("exact_on_move", "exact", sub & moved),
                ("entities", "entities", sub),
                ("hall", "hall", sub),
                ("terrain", "terrain", stable & sub[:, None]),
                ("stable_error", "mse", stable & sub[:, None]),
                ("mse", "mse", sub[:, None]),
            ]:
                if group == "controls" and key not in ["entities", "hall", "terrain", "stable_error", "mse"]:
                    continue
                current[key] = measure(ep, v[metric], filter_, normal[metric])
            if group != "controls":
                current["vs_real"] = measure(ep, v["persist"], sub, real_active)
            groups[group] = current
        out[arm] = groups
        compact[arm] = np.stack(
            [v[k] for k in ("persist", "moved", "still", "exact", "hall", "entities")], -1
        )
        print(
            arm,
            [
                (k, round(z["mean"], 4))
                for k, z in groups["all"].items()
                if k in ("local", "moved", "same", "exact_on_move", "hall", "terrain", "mse") and z
            ],
        )
    if not partial:
        save(
            "sweep_summary",
            **compact,
            ep=ep,
            label=label,
            step=step,
            idx=ix,
            truth=survived,
            moved=moved,
            real_active=real_active,
        )
        write("sampler", out)


if __name__ == "__main__":
    report("--partial" in sys.argv)
