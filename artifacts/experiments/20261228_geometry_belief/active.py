"""Only dates and camera-local samples on the evidence side. The fast state supplies geometry.
All reads for the estimated route use the same matrix as the old-view selection for later writes.
"""

from pathlib import Path
import json, time, sys
import numpy as np, torch
from scipy.fft import dct
import walk_data as W
import trust as T
import transfer as X
import attribution as A
from walk_data import E, ROOT, OUT, RAY, turn, addresses
from hidden import l2

LENGTH = 1001
ROUNDS = W.TIMES[::8]
RANKS = (12, 64, 128, 256, 512)
FOLDER = OUT / "active"
FOLDER.mkdir(exist_ok=True)


def code(p):
    return np.concatenate([p[..., :2], np.cos(p[..., 2:]), np.sin(p[..., 2:])], axis=-1)


def unpack(x):
    return np.concatenate([x[..., :2], np.arctan2(x[..., 3:], x[..., 2:3])], axis=-1)


def bases():
    full = dct(np.eye(LENGTH, dtype="float64"), type=2, norm="ortho", axis=1)
    pos = np.concatenate([E.sensor(g)["pose"] for g in E.FIT], axis=0).astype("float64")
    assert pos.shape == (240, LENGTH, 3)
    reach = W.reach()
    z = code(pos) * np.array([1.0, 1.0, reach, reach])
    # Subtract constants by construction. The first basis vector remains the constant.
    a = z.transpose(0, 2, 1).reshape(-1, LENGTH) @ full[:, 1:]
    values, directions = np.linalg.eigh(a.T @ a)
    learned = np.c_[full[:, 0], full[:, 1:] @ directions[:, ::-1]]
    for q in [full, learned]:
        assert abs(q.T @ q - np.eye(LENGTH)).max() < 2.0e-11
    return dict(dct=full, fit=learned), reach


class Carry:
    """The entire and only trajectory state. B is fixed across all mazes.
    The current camera is a measured input. It is never reconstructed from the archive.
    """

    __slots__ = ("t", "basis", "mass", "value", "current")

    def __init__(self, basis, n):
        self.basis = basis
        self.t = -1
        self.mass = np.cumsum(basis, axis=0)
        self.value = np.zeros((n, 4, basis.shape[-1]))
        self.current = None

    def consume(self, arriving):
        assert len(arriving) == len(self.value)
        # This multiplication batches consecutive additive writes without intermediate queries.
        x = code(arriving.astype("float64"))
        at = self.t + 1
        self.t += arriving.shape[1]
        assert self.t < len(self.basis)
        self.value += x.transpose(0, 2, 1) @ self.basis[at : self.t + 1]
        self.current = x[:, -1].copy()

    def centered(self):
        return self.value - self.current[:, :, None] * self.mass[self.t]

    def read(self, j, s):
        assert np.max(s) <= self.t
        x = self.current[j] + (self.centered()[j] @ self.basis[s, :, None])[..., 0]
        return unpack(x)

    def propose(self, reach):
        available = self.t - 64
        assert available >= 65
        # Search earlier pose estimates from the same H. No old trajectory argument.
        x = (self.centered() @ self.basis[:available].T).transpose(0, 2, 1) + self.current[:, None]
        q = unpack(x)
        dist = l2(q[..., :2] - self.current[:, None, :2]) ** 2
        dist += reach**2 * l2(code(q)[..., 2:] - self.current[:, None, 2:]) ** 2
        a = dist.argmin(-1)
        dist[np.abs(np.arange(available) - a[:, None]) < 32] = np.inf
        b = dist.argmin(-1)
        ids = np.stack([a, b], 1)
        assert np.all(abs(a - b) >= 32) and np.max(ids) <= self.t - 65
        old = q[np.arange(len(q))[:, None], ids]
        return ids, old


def screen(cameras, current, dest, cells, distance, correction=0.0):
    offset = RAY[cells] * distance[:, None]
    place = cameras[:, :2] + turn(cameras[:, 2], offset[:, :2]) + correction
    return addresses.project(np.c_[place, offset[:, 2]], current, dest).astype(float)


def answers(basis, pose, rows, reach, seek):
    # Only pass the arrived samples to Carry. Source cells and target locations never enter the state.
    lane, s, k, t, c = rows.T
    state = Carry(basis, len(pose))
    predicted = np.empty((len(rows), 3))
    mark = np.zeros(len(rows), bool)
    stamps = ROUNDS if seek else ()
    selection = []
    original = []
    for u in sorted(set(t) | set(stamps)):
        state.consume(pose[:, state.t + 1 : u + 1])
        i = np.where(t == u)[0]
        if len(i):
            predicted[i] = state.read(lane[i], s[i])
            mark[i] = True
        if seek and u in stamps:
            d, z = state.propose(reach)
            selection.append(d)
            original.append(z)
    assert mark.all()
    if not seek:
        return predicted, None
    return predicted, (np.stack(selection, 1), np.stack(original, 1), pose[:, ROUNDS].copy())


def support(rays, sector, source):
    assert set(rays) == {"rgb", source}
    # The sector contains only indices, inferred earlier poses and present sensed poses.
    old, where, now = sector
    size = len(now)
    disp = turn(-now[:, :, None, 2], where[..., :2] - now[:, :, None, :2])
    heading = where[..., 2] - now[:, :, None, 2]
    age = np.log1p(ROUNDS[None, :, None] - old)
    extra = np.stack([disp[..., 0] / 3, disp[..., 1] / 3, np.sin(heading), np.cos(heading), age / 6], -1)
    info = dict(
        j=np.repeat(np.arange(size), len(ROUNDS)),
        t=np.tile(ROUNDS, size),
        s=old.reshape(-1, 2),
        relation=disp.reshape(-1, 2, 2),
        heading=heading.reshape(-1, 2),
    )
    count = len(info["j"])
    values = []
    for j in range(0, count, 320):
        event = E.subset(info, slice(j, j + 320))
        features = E.compare(rays, event, None, np.zeros((len(event["j"]), 2, 2), "float32"), source)
        values.append(features.astype("float32"))
    measurements = torch.from_numpy(np.concatenate(values, axis=0))
    inputs = []
    for i, seed in enumerate(E.SEEDS):
        weights = torch.load(E.files(source, seed), map_location="cpu", weights_only=True)
        signals = E.guess(dict(features=measurements), weights).numpy().reshape(size, len(ROUNDS), 2, 2)
        shifted = turn(now[:, :, None, 2], signals).astype("float32")
        feat = measurements.half().float().view(size, len(ROUNDS), 2, -1)
        model = T.L.restore("time", seed)[0]
        motion = torch.from_numpy(shifted)
        a, b = model.weight(motion, feat, torch.from_numpy(extra.astype("float32")))
        basis = model.basis()[None].expand(size, -1, -1)
        inputs.append((basis, torch.from_numpy(old), motion, a, b))
    return inputs


def recover(inputs, rows):
    j, s, _, t, _ = rows.T
    mu = json.loads((ROOT / "attribution.json").read_text())["fade"]
    keys = T.selected()
    shifted = []
    for seed, p in zip(E.SEEDS, inputs):
        h = A.standalone(p, mu)
        proposal = (h[j, t] @ p[0][j, s, :, None])[..., 0]
        hst = T.trace(h[:, ROUNDS], *p[2:])
        at = (t - 130) // 8
        v = T.features(hst[j, at.clip(min=0)], proposal, h[j, t])
        a = T.readout(v, keys[str(seed)])["selected"]
        a[at < 0] = 0.0
        shifted.append((a[:, None] * proposal).numpy())
    return shifted


def retrieve_sector(pose, reach):
    from unittest.mock import patch

    with patch.object(W, "TIMES", ROUNDS):
        old = W.choose(pose, reach)
    return old, pose[np.arange(len(pose))[:, None, None], old], pose[:, ROUNDS]


def selection(reference, alternative):
    a, x, b = reference
    same = (a == alternative[0]).mean((1, 2))
    discrepancy = l2(x[..., :2] - alternative[1][..., :2])
    return same, discrepancy.mean((1, 2))


def one(raw, g, rows, grade, books, reach):
    trace = W.perceived(raw["pose"], g, grade)
    lane, s, k, t, c = rows.T
    current = trace[lane, t]
    original = trace[lane, s]
    files = retrieve_sector(trace, reach)
    test = {}
    for name, book in books.items():
        for rank in RANKS:
            key = f"{name}{rank}"
            test[key] = answers(book[:, :rank], trace, rows, reach, rank == 256)
    test["external"] = original, files
    test["complete"] = answers(books["dct"], trace, rows, reach, True)
    z = dict(maze=24 * g + lane, delay=t - s)
    for tag, (views, sector) in test.items():
        z[tag + "_error"] = l2(views[:, :2] - original[:, :2])
        z[tag + "_heading"] = np.degrees(np.arccos(np.clip(np.cos(views[:, 2] - original[:, 2]), -1.0, 1.0)))
        if tag == "complete":
            assert max(z[tag + "_error"]) < 1.0e-7
            assert max(z[tag + "_heading"]) < 0.0001
        if sector is not None:
            z[tag + "_same"], z[tag + "_difference"] = selection(files, sector)
        for source in W.SIGNALS:
            depth = raw[source][lane, s, k]
            f = lambda off: screen(views, current, c, k, depth, off)
            z[f"{tag}_{source}_base"] = f(0.0)
            if sector is not None:
                rays = {k: raw[k] for k in ("rgb", source)}
                params = support(rays, sector, source)
                proposals = recover(params, rows)
                z[f"{tag}_{source}_live"] = np.stack([f(v) for v in proposals])
            if tag == "complete":
                assert np.array_equal(f(0.0), z[f"external_{source}_base"])
    return z


@torch.no_grad()
def checks():
    books, reach = bases()
    sample = E.sensor(10)
    p = W.perceived(sample["pose"], 10, "poor")[:2]
    # Compare complete rank, one-step scan, grouped updates, and arbitrary coordinate changes.
    group = np.arange(2)[:, None]
    old = np.arange(0, 900, 7)[None]
    out = {}
    for name in ("fit", "dct"):
        for rank in (12, 256, 1001):
            b = books[name][:, :rank]

            def run(z, serial=False):
                st = Carry(b, 2)
                if serial:
                    for u in range(930):
                        st.consume(z[:, u : u + 1])
                else:
                    st.consume(z[:, :930])
                return st.read(group, old), st.propose(reach)

            x, op = run(p)
            step, sop = run(p, True)
            future = p.copy()
            future[:, 930:] = 50.0
            y, yp = run(future)
            assert np.array_equal(x, y) and np.array_equal(op[0], yp[0])
            r = p.astype("float64")
            r[..., :2] = turn(1.13, r[..., :2]) + np.array([15.0, -32.0])
            r[..., 2] += 1.13
            rotated, rotchosen = run(r)
            rotated[..., :2] = turn(-1.13, rotated[..., :2] - np.array([15.0, -32.0]))
            rotated[..., 2] -= 1.13
            gap = lambda a, q: float(abs(code(a) - code(q)).max())
            out[f"{name}{rank}"] = dict(
                future=0,
                rotation=gap(x, rotated),
                scan=gap(x, step),
                raw=gap(x, p[group, old].astype("float64")),
                selected=int((op[0] == rotchosen[0]).sum()),
            )
            assert gap(x, rotated) < 1.0e-8 and gap(x, step) < 1.0e-8
            if rank == 1001:
                assert gap(x, p[group, old].astype("float64")) < 1.0e-8
    print(out, flush=True)
    (ROOT / "active_check.json").write_text(json.dumps(out, indent=1) + "\n")


def scores(sections):
    merge = lambda key: np.concatenate([a[key] for a in sections], -1)
    group = merge("maze")
    out = dict(n=len(group), walks=len(np.unique(group)), fits={})
    for name in ("external", "complete", *[f"{n}{s}" for n in ("dct", "fit") for s in RANKS]):
        row = out["fits"][name] = {}
        measure = lambda v: E.interval(v, group)
        angle = merge(name + "_heading")
        error = merge(name + "_error")
        row.update(position=measure(error), angle=measure(angle))
        if name + "_same" in sections[0]:
            row["compared_identical"] = float(merge(name + "_same").mean())
            row["mean_camera_gap"] = float(merge(name + "_difference").mean())
        for k in W.SIGNALS:
            a = row[k] = {}
            first = merge(name + "_" + k + "_base")
            outside = merge("external_" + k + "_base")
            a.update(base=measure(first), vs_file=measure(first - outside))
            if name + "_" + k + "_live" in sections[0]:
                shifted = merge(name + "_" + k + "_live")
                target = merge("external_" + k + "_live")
                a.update(
                    interpreted=measure(shifted.mean(0)),
                    vs_external=measure((shifted - target).mean(0)),
                    recovered=measure(shifted.mean(0) - first),
                    vs_original=measure(shifted.mean(0) - outside),
                    by_fit=(shifted - first).mean(1).tolist(),
                )
    return out


@torch.no_grad()
def run(mode):
    books, reach = bases()
    groups = E.DEV if mode == "dev" else (140, 141, 130, 131)
    rows = W.old_queries() if mode == "dev" else X.panel(groups)[0]
    times = time.monotonic()
    out = {}
    for grade in ("poor", "clean"):
        fractions = []
        for g in groups:
            dest = FOLDER / f"{grade}-{g}.npz"
            if not dest.exists():
                a = one(E.sensor(g), g, rows[rows[:, 0] == g, 1:], grade, books, reach)
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez(f, **a, digest=fingerprint())
                dest.with_suffix(".part").replace(dest)
            v = dict(np.load(dest))
            assert str(v.pop("digest")) == fingerprint()
            fractions.append(v)
            print(g, grade, round(time.monotonic() - times, 1), flush=True)
        z = out[grade] = scores(fractions)
        for k, row in z["fits"].items():
            a = row["estimated"]
            print(
                grade,
                k,
                round(row["position"][0], 4),
                round(row["angle"][0], 3),
                *(round(a[v][0], 5) for v in ("base", "interpreted", "vs_external") if v in a),
                round(row.get("compared_identical", 0.0), 4),
                flush=True,
            )
    (ROOT / f"active_{mode}.json").write_text(json.dumps(out, indent=1) + "\n")


def fingerprint():
    import hashlib

    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        if mode == "check":
            checks()
        else:
            assert mode in ("dev", "extra")
            run(mode)
