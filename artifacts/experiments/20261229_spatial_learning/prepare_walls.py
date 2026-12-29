"""Rebuild local comparison inputs for both versions. Only the simulator outcomes previously retained."""

from base29 import torch, np, sha, HERE, G, save, GPU, SP, record, RUN
from pathlib import Path
import sys, json, time

assert not GPU
import observation29 as O
import data_view
import core29 as C

OUT = RUN / "doors"
OUT.mkdir(exist_ok=True)


def list_all():
    src = json.loads((G / "opening_census.json").read_text())
    pairs = {}
    for item, scene in src.items():
        if scene["g"] == 10:
            continue
        source = G / "run/opening" / f"door-{item}.npz"
        if not source.exists():
            continue
        with np.load(source) as f:
            assert json.loads(str(f["item"])) == scene
            assert sha(G / "door_render.py") == str(f["source"])
            info = json.loads(str(f["metadata"]))
            assert info["max_position"] < 1.0e-6 and "llvmpipe" in info["renderer"]
            changes = f["change"]
        options = []
        for earlier, t, gap in info["gap"]:
            impact = changes[t, 4]
            if gap < 65 or impact < 12 or 2 * impact < changes[t, 1]:
                continue
            if changes[:t, 4].max() < 49 or changes[:t, 4].sum() < 0.8 * changes[:t, 1].sum():
                continue
            assert not changes[t - 65 : t].any()
            options.append((int(impact), -int(t), int(gap)))
        if options:
            impact, when, gap = max(options)
            pairs[item] = dict(
                g=scene["g"], j=scene["j"], time=-when, delay=gap, impact=impact, hash=sha(source)
            )
    assert len(pairs) == 56, len(pairs)
    return pairs


def RGB(x):
    return (
        data_view.retina(x[..., :3])
        .unfold(2, 3, 3)
        .unfold(3, 3, 3)
        .mean((-2, -1))
        .round()
        .byte()
        .reshape(len(x), 3, 81)
        .transpose(1, 2)
        .numpy()
    )


def prepare(modes):
    pairs = list_all()
    tic = time.monotonic()
    for i, (key, r) in enumerate(pairs.items()):
        g, j, t = r["g"], r["j"], r["time"]
        tape = record(g, j)
        source = G / "run/opening" / f"door-{key}.npz"
        with np.load(source) as f:
            assert sha(source) == r["hash"]
            take = f["frame"] <= t
            times = f["frame"][take]
            frame = f["image"][take]
            ranges = f["depth"][take].reshape(-1, 81)
        assert times[-1] == t and times[-2] <= t - 66
        image = tape["frames"][0]
        changed = np.max(abs(image[t].numpy().astype(int) - frame[-1].astype(int)), axis=-1) >= 3
        mask = changed.reshape(9, 7, 9, 7).any((1, 3)).reshape(81)
        assert mask.any()
        image[times] = torch.from_numpy(frame)
        depth = SP.point(tape["position"])[0, :, :, 3].clone().numpy()
        depth[times] = ranges
        raw = dict(correct=depth, rgb=RGB(image))
        for mode in modes:
            parent = C.load(g, mode, 28439)
            picks = parent["selected"][j].long().numpy()
            pf = parent["pose"][j].numpy()
            x, b = O.field(pf, picks, raw, tape["action"][0, :-1])
            assert torch.equal(b[t - 64 : t], parent["body"][j, t - 64 : t])
            dest = OUT / f"{key}-{mode}.npz"
            with dest.with_suffix(".part").open("wb") as stream:
                np.savez(
                    stream,
                    index=times,
                    image=frame,
                    ranges=ranges,
                    mask=mask,
                    points=x[: t + 1].half().numpy(),
                    body=b[: t + 1].numpy(),
                    header=json.dumps(r),
                    source=sha(__file__),
                )
            dest.with_suffix(".part").replace(dest)
        if i % 8 == 0:
            print(i, key, int(mask.sum()), time.monotonic() - tic, flush=True)
        C.D.shard.cache_clear()
    save(
        "wall_inputs",
        dict(data=pairs, source=sha(__file__), sensor=sha(HERE / "observation29.py"), regimes=modes),
    )


if __name__ == "__main__":
    prepare(sys.argv[1].split(","))
