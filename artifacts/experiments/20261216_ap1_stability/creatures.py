"""Per-step birth, retention and dropout, corrected for camera motion with independent game controls."""

from .base import A, C, output, measure, np, torch, write, save
import scipy.ndimage as ndi
import sys


def grids(d):
    return np.concatenate([e["grid"].reshape(-1, 63) for e in C.G.episode_grids(d.l)])


def classifier():
    return C.S.load_reader(C.W / "s1/results.reader.pt", C.W / "ckpt_10.pt", "cpu")


@torch.no_grad()
def decode(reader, p, v):
    x = torch.from_numpy(p.reshape(-1, *p.shape[-2:])).float()
    light = torch.from_numpy(v.reshape(-1, v.shape[-1])).float()
    cells = []
    for start in range(0, len(light), 512):
        b = light[start : start + 512]
        inp = torch.cat([x[start : start + 512, :63], b[:, None].expand(-1, 63, -1)], -1)
        cells.append(reader(inp.flatten(0, 1))["kind"].reshape(len(b), 63, -1).softmax(-1))
    probs = torch.cat(cells).numpy().reshape(*v.shape[:-1], 63, 5)
    probs[..., 31, :] = [1, 0, 0, 0, 0]
    return probs


def one_frames():
    d = C.Data()
    s = np.load(C.W / "s1/results.samples.npz")
    lab = grids(d)
    lab[:, 31] = 0
    ep = s["episode"].astype(int)
    t = s["time"].astype(int)
    assert (t > 0).all()
    ix = d.starts[ep] + t
    delta = d.l["s_pos"][ix].astype(int) - d.l["s_pos"][ix - 1].astype(int)
    grid = lab[ix]
    old = lab[ix - 1]
    reader = classifier()
    info = {}
    for name in ["generated", "prior", "zero_record"]:
        p = s[name + "_p"]
        n = len(p)
        prob = decode(reader, p, s[name + "_v"])
        for mode, kind in [("mode", prob.argmax(-1)), ("mass", prob)]:
            results = {}
            for j, label in enumerate(C.G.KINDS, 1):
                a = old[:n] == j
                actual = grid[:n] == j
                w = (kind == j) if mode == "mode" else kind[..., j]
                # Candidate current sightings reachable by one orthogonal step from the actual last frame.
                x = np.arange(63)[None] + (delta[:n] @ [9, 1])[:, None]
                inside = (np.abs(C.Q.OFF[None] + delta[:n, None]) <= [3, 4]).all(-1)
                ndi.maximum_filter(
                    a.reshape(n, 7, 9).astype(np.uint8),
                    footprint=np.array([[[0, 1, 0], [1, 1, 1], [0, 1, 0]]]),
                    mode="constant",
                )
                prev = np.take_along_axis(a, x.clip(0, 62), 1) & inside
                # Include arrivals one step inside the new screen from an old edge. Pad by one for shifts.
                pad = np.pad(a.reshape(n, 7, 9), ((0, 0), (1, 1), (1, 1)))
                ext = ndi.maximum_filter(
                    pad.astype(np.uint8),
                    footprint=np.array([[[0, 1, 0], [1, 1, 1], [0, 1, 0]]]),
                    mode="constant",
                )
                around = (
                    np.take_along_axis(
                        ext.reshape(n, -1), 49 + (C.Q.OFF @ [11, 1])[None] + (delta[:n] @ [11, 1])[:, None], 1
                    )
                    > 0
                )
                assert (prev <= around).all()
                # Compare support in both directions. A single isolated previously visible creature in the inner view.
                oldxy = C.Q.OFF[a.argmax(1)] - delta[:n]
                eligible = (a.sum(1) == 1) & (np.abs(oldxy) <= [2, 3]).all(1)
                near = np.abs(C.Q.OFF[None] - oldxy[:, None]).sum(-1) <= 1
                # For probabilities this is expected local count, not probability of any.
                row = {}

                def count(tag, mask):
                    row[tag] = measure(ep[:n], (w * mask).sum(1), y=(actual * mask).sum(1))

                for k, ms in [
                    ("total", True),
                    ("same", prev),
                    ("moved", around & ~prev),
                    ("outside", ~around),
                    ("edge", ~around & ~inside),
                    ("novel_interior", ~around & inside),
                ]:
                    count(k, ms)
                row["singleton"] = measure(ep[:n], (w * near).sum(1), eligible, (actual * near).sum(1))
                if mode == "mode":
                    row["persisted"] = measure(ep[:n], (w & near).any(1), eligible, (actual & near).any(1))
                    row["persisted_night"] = measure(
                        ep[:n],
                        (w & near).any(1),
                        eligible & (d.l["s_light"][ix[:n]] < 0.5),
                        (actual & near).any(1),
                    )
                    row["persisted_day"] = measure(
                        ep[:n],
                        (w & near).any(1),
                        eligible & (d.l["s_light"][ix[:n]] >= 0.5),
                        (actual & near).any(1),
                    )
                results[label] = row
                if name == "generated":
                    print(
                        label,
                        mode,
                        [
                            (k, round(r["mean"], 4), round(r["reference"], 4))
                            for k, r in row.items()
                            if r and k in ("total", "same", "moved", "outside", "persisted")
                        ],
                        flush=True,
                    )
            info[name + "_" + mode] = results
        if name == "generated":
            save("one", ep=ep, t=t, pred=prob.argmax(-1).astype("i1"), true=grid, old=old, delta=delta)
    output("one-step")
    write("one_step", info)


def check_reader():
    d = C.Data()
    s = A.load_parts("dream", 24)
    ep = s["ids"]
    ix = d.starts[ep, None] + s["offset"][:, None] + 96 + np.arange(15)
    lab = grids(d)
    lab[:, 31] = 0
    truth = lab[ix]
    reader = classifier()
    results = {}
    arrays = {}
    for name in ["real", "sample", "sensed", "prior"]:
        p = s["factual" if name == "real" else name + "_p"]
        v = s["v" if name == "real" else name + "_v"]
        probs = decode(reader, p, v)
        pred = probs.argmax(-1)
        arrays[name] = pred.astype(np.int8)
        arrays[name + "_prob"] = probs.astype(np.float16)
        q = {}
        for k, kind in enumerate(C.G.KINDS, 1):
            hit = pred == k
            actual = truth == k
            q[kind] = dict(
                count=measure(ep, hit.sum(-1), y=actual.sum(-1)),
                soft_count=measure(ep, probs[..., k].sum(-1), y=actual.sum(-1)),
            )
            if name == "real":
                q[kind].update(recall=measure(ep, hit, actual), precision=measure(ep, actual, hit))
        results[name] = q
        output(
            name, [(k, round(r["count"]["mean"], 3), round(r["count"]["reference"], 3)) for k, r in q.items()]
        )
    save("kinds", **arrays, truth=truth, previous=lab[ix[:, 0] - 1], ep=ep)
    write("reader", results)


if __name__ == "__main__":
    check_reader()
    if "--quick" not in sys.argv:
        one_frames()
