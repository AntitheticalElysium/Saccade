"""Resource planning. Count actual transitions and profile lossless frame compression on existing TRAIN."""

from pathlib import Path
import numpy as np, json, time, zlib
from saccade import data as D, train as T
from outcomes import R, read


def census():
    detail = []
    for g in range(28, 37):
        m, val = read(g)
        for j, L in enumerate(m["length"]):
            ok = m["valid"][j] & ~m["first"][j]
            assert ok.sum() == 5000
            step = np.where(ok)[0]
            life = m["life"][j, step]
            assert life[0] == 1
            eps = m["eps"][j]
            gpos = m["pos"][j, step]
            # Aggregate entering terrain coverage from all positions already occupied by the body in the previous lives.
            sensed = np.zeros((64, 64), bool)
            block = np.arange(7)[:, None] * 64 + np.arange(9)[None, :] - 3 * 64 - 4
            unseen = []
            for c in np.unique(life):
                p = gpos[life == c]
                unseen.append(np.stack([sensed[x, y] for x, y in p]))
                sensed[p[:, 0], p[:, 1]] = True
            revisit = np.concatenate(unseen)
            for h in [1250, 2500, 5000]:
                hits = m["reward"][j, step[:h]] < -0.19
                # Natural reward, including other causes. No source or damage label used.
                first = life[:h] == 1
                paid = hits & ~first
                detail.append(
                    [
                        h,
                        float(eps),
                        int(life[h - 1]),
                        float((~first).mean()),
                        revisit[:h].mean(),
                        int(paid.sum()) * 1000 / h,
                    ]
                )
    q = np.asarray(detail)
    return {
        str(h): {
            str(e): dict(
                zip(
                    ["lives", "later_share", "earlier_position", "large_decreases_later_per_1k"],
                    q[(q[:, 0] == h) & ((q[:, 1] == e) if e != "all" else True), 2:].mean(0).tolist(),
                )
            )
            for e in ["all", *np.unique(q[:, 1])]
        }
        for h in [1250, 2500, 5000]
    }


def pack():
    eps = D.load_split(T.load_cfg())["train"]
    rg = np.random.default_rng(1234150)
    off = D.frame_offsets(eps)
    k = rg.choice(off[-1], 8192, replace=False)
    ids = np.searchsorted(off, k, side="right") - 1
    frames = np.stack([D.frames_of(eps[i], int(t - off[i]), int(t - off[i]))[0] for i, t in zip(ids, k)])
    out = {}

    def tiled(x):
        return np.ascontiguousarray(x.reshape(-1, 9, 7, 9, 7, 3).transpose(0, 1, 3, 2, 4, 5))

    for kind, blocks in [("frame", frames), ("tiled", tiled(frames))]:
        b = [zlib.compress(v.tobytes(), 6) for v in blocks]
        tt = time.monotonic()
        raw = np.frombuffer(b"".join(zlib.decompress(q) for q in b), np.uint8).reshape(blocks.shape)
        sec = time.monotonic() - tt
        if kind == "tiled":
            raw = raw.transpose(0, 1, 3, 2, 4, 5).reshape(-1, 63, 63, 3)
        assert np.array_equal(raw, frames)
        out[kind] = dict(
            mean_bytes=np.mean([len(q) for q in b]),
            mb_per_64step_update=sum(map(len, b)) / 8 / 2**20,
            decode_ms_1024=sec * 125,
        )
    return out


if __name__ == "__main__":
    d = dict(census=census(), compression=pack())
    (R / "scale.json").write_text(json.dumps(d, indent=1) + "\n")
    print(d["compression"])
    print({k: v["all"] for k, v in d["census"].items()})
