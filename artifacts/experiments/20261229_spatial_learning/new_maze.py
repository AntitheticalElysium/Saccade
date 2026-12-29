"""Fresh CPU records. Use the original player, camera and ray judge one slot at a time, outside the corpus."""

from pathlib import Path
import json, os, sys, hashlib, inspect, gc, time, subprocess
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "20261228_geometry_belief"
OFFICIAL = HERE.parent / "20261223_maze_judge"
HOME = HERE / "run/fresh"
PREFIX = 2026122907


def stamp(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha0():
    return dict(
        capture=stamp(__file__),
        collector=stamp(OFFICIAL / "collect.py"),
        judge=stamp(OFFICIAL / "panel.py"),
        renderer=stamp(OLD / "recolour.py"),
    )


def original_seeds():
    return {
        int(np.random.default_rng([20261223, g, j]).integers(1, 2**31))
        for g in range(142)
        for j in range(24)
    }


def expected():
    prior = original_seeds()
    new = [
        int(np.random.default_rng([PREFIX, g, j]).integers(1, 2**31))
        for g in range(202, 210)
        for j in range(24)
    ]
    assert len(set(new)) == len(new) == 192 and set(new).isdisjoint(prior)
    return new


def material(g, j):
    slot = HOME / f"{g}-{j}"
    return slot, slot / f"raw-{g:05d}.npz", slot / f"cells-{g:05d}.npz", slot / "receipt.json"


def one(g, j, cpu, S, P):
    start = time.monotonic()
    test = g == 2 and j == 0
    assert test or (202 <= g <= 209 and 0 <= j < 24)
    folder, raw, cell, done = material(g, j)
    folder.mkdir(exist_ok=True, parents=True)
    if done.exists():
        data = json.loads(done.read_text())
        assert data["versions"] == sha0() and data["raw"] == stamp(raw) and data["cells"] == stamp(cell)
        return
    S.SEED = 20261223 if test else PREFIX
    S.RAW = folder
    P.OUT = folder
    # Prior DEV did not have the long turns later added to TRAIN.
    S.TURNS = np.zeros(24, dtype=bool)
    z, player, size, seed = S.new(g, j)
    assert size == (9 if (g + j) % 2 == 0 else 15) and player.habit != "turns"
    assert seed == int(np.random.default_rng([S.SEED, g, j]).integers(1, 2**31))
    gl = z.inner.physics.contexts.gl
    with gl.make_current() as ctx:
        device = ctx.call(cpu.renderer)
    assert "llvmpipe" in device.lower(), device
    objects = z.d.geom_xpos[z.geoms].astype(np.float64)
    row, states = S.play(z, player, 1000, False)
    assert len(states) == 0 and len(row["image"]) == 1001
    out = {f"{j}_{k}": np.asarray(value, dtype=S.TYPES[k]) for k, value in row.items()}
    out.update(
        {
            f"{j}_objects": objects,
            f"{j}_layout": z.layout.astype(np.uint8),
            f"{j}_colours": z.colours,
            f"{j}_size": size,
            f"{j}_seed": seed,
        }
    )
    z.env.close()
    del z, player
    with raw.with_suffix(".part").open("wb") as f:
        np.savez(f, **out)
    raw.with_suffix(".part").replace(raw)
    gen = time.monotonic() - start
    if test:
        path = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw/raw-00002.npz"
        with np.load(path) as f:
            for k in out:
                assert np.array_equal(f[k], out[k]), (k, out[k].shape, f[k].shape)
    # Only change the range of slots. The entire implementation of frame selection and cell visibility is frozen.
    src = inspect.getsource(P.cells)
    assert src.count("for j in range(C.N):") == 1
    env = dict(P.__dict__, ONE=j)
    exec(compile(src.replace("for j in range(C.N):", "for j in [ONE]:"), "<one maze>", "exec"), env)
    env["cells"](g)
    with np.load(cell) as c:
        assert len(c["label"]) == 48 * 81 and (c["batch"] == g).all() and (c["slot"] == j).all()
        count = int((c["label"] == 4).sum())
        if test:
            with np.load(Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz") as panel:
                key = np.flatnonzero((panel["mazes"] == [g, j]).all(1)).item()
                mask = panel["cell_maze"] == key
                for k in ("t", "cell", "size", "label", "last", "kind", "angle", "today"):
                    assert np.array_equal(c[k], panel["cell_" + k][mask]), k
    info = dict(
        g=g,
        j=j,
        seed=seed,
        size=size,
        device=device,
        versions=sha0(),
        raw=stamp(raw),
        cells=stamp(cell),
        label_count=count,
        collect=gen,
        runtime=time.monotonic() - start,
    )
    temp = done.with_suffix(".part")
    temp.write_text(json.dumps(info, indent=1))
    temp.replace(done)
    print(
        g,
        j,
        "complete",
        device[:12],
        size,
        seed,
        count,
        round(gen, 2),
        round(info["runtime"], 2),
        flush=True,
    )
    gc.collect()


def child(g, slots):
    sys.path.insert(0, str(OLD))
    import recolour as cpu
    from recolour import S
    import panel as P

    assert Path(P.__file__).parent == Path(S.__file__).parent == OFFICIAL and S is P.C
    for j in slots:
        one(g, j, cpu, S, P)


def run(groups):
    expected()
    assert json.loads(material(2, 0)[3].read_text())["versions"] == sha0()
    for g in groups:
        assert 202 <= g <= 209
        for a in range(0, 24, 3):
            missing = [str(j) for j in range(a, a + 3) if not material(g, j)[3].exists()]
            if missing:
                subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).resolve()), "one", str(g), *missing],
                    check=True,
                )
        print("batch", g, "complete", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "one":
        child(int(sys.argv[2]), [int(x) for x in sys.argv[3:]])
    else:
        run([int(s) for s in sys.argv[1:]])
