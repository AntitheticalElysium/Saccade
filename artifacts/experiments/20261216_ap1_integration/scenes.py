"""Prepare lossless arrays of real observations and actual fixation metadata for the inline viewer."""

import json
import zlib
import base64
from .common import D, Data, G, HERE, OUT, np, read


def main():
    d = Data()
    choices = read(HERE / "illustrations.json")
    entries = []
    for source in choices:
        i, t = source["ep"], source["t"]
        t0 = min(t - 7, d.lengths[i] - 14)
        raw = D.frames_of(d.ep[i], t0, t0 + 14)
        assert raw.dtype == np.uint8 and raw.shape == (15, 63, 63, 3)
        # Each observation is original data, losslessly stored and checked.
        z = base64.b64encode(zlib.compress(raw.tobytes(), 9)).decode()
        assert zlib.decompress(base64.b64decode(z)) == raw.tobytes()
        idx = d.starts[i] + t0 + np.arange(15)
        coord = d.tape[idx]
        kinds = []
        for frame, f in zip(idx, coord):
            names = []
            for k, species in enumerate(G.KINDS):
                rel = d.l["s_" + species + "_p"][frame] - d.l["s_pos"][frame].astype(int)
                cells = rel + [3, 4]
                mask = (
                    d.l["s_" + species + "_m"][frame].astype(bool)
                    & rel.any(1)
                    & (np.abs(rel) <= [3, 4]).all(1)
                )
                match = (np.abs(cells - f) <= 1).all(1) & mask
                if match.any():
                    names.append(["Zombie", "Cow", "Skeleton", "Arrow"][k])
            kinds.append(" · ".join(names) or "None")
        entries.append(
            dict(
                ep=i,
                title=source["label"],
                focus=t - t0,
                first=t0,
                rgb=z,
                coord=coord.tolist(),
                objects=kinds,
            )
        )
    (OUT / "viewer.json").write_text(json.dumps(entries, default=int, separators=(",", ":")))


if __name__ == "__main__":
    main()
