"""A lifted planar turn as memory of rotation. No access to old addresses."""

import json, sys, time
import numpy as np, torch
from unittest.mock import patch
import active as A
from active import E, W, X, ROOT, LENGTH, code, turn, l2
from scipy.fft import dct
from collections import defaultdict


class Lift:
    __slots__ = ("t", "basis", "mass", "value", "current")

    def __init__(self, basis, n):
        k = basis.shape[1]
        assert k in [256, 512]
        self.t = -1
        self.basis = basis
        self.mass = np.cumsum(basis, axis=0)
        self.value = np.zeros((n, 2 * 256 + k))
        self.current = None

    def consume(self, arriving):
        # The relative heading is the running sum of the same angular displacements.
        assert len(arriving) == len(self.value)
        if self.t >= 0:
            assert abs(self.current[:, 2] - arriving[:, 0, 2]).max() < np.pi
        if arriving.shape[1] > 1:
            assert abs(np.diff(arriving[..., 2], axis=1)).max() < np.pi
        s = self.t + 1
        self.t += arriving.shape[1]
        b = self.basis[s : self.t + 1]
        self.value[:, :512] += (arriving[..., :2].transpose(0, 2, 1) @ b[:, :256]).reshape(len(arriving), 512)
        self.value[:, 512:] += arriving[..., 2] @ b
        self.current = arriving[:, -1].astype("float64")

    def centered(self):
        pos = self.value[:, :512].reshape(-1, 2, 256) - self.current[:, :2, None] * self.mass[self.t, :256]
        yaw = self.value[:, 512:] - self.current[:, 2:3] * self.mass[self.t]
        return pos, yaw

    def read(self, j, s):
        assert np.max(s) <= self.t
        pos, yaw = self.centered()
        p = self.current[j, ..., :2] + (pos[j] @ self.basis[s, :256, None])[..., 0]
        turn = self.current[j, ..., 2] + (yaw[j] * self.basis[s]).sum(-1)
        return np.concatenate([p, turn[..., None]], axis=-1)

    def propose(self, reach):
        valid = self.t - 64
        pos, yaw = self.centered()
        p = (pos @ self.basis[:valid, :256].T).transpose(0, 2, 1)
        face = yaw @ self.basis[:valid].T
        dist = (p**2).sum(-1) + 2 * reach * reach * (1.0 - np.cos(face))
        a = dist.argmin(-1)
        dist[abs(np.arange(valid) - a[:, None]) < 32] = np.inf
        ids = np.stack([a, dist.argmin(-1)], -1)
        assert np.all(abs(np.diff(ids)) >= 32) and np.all(ids <= self.t - 65)
        return ids, self.read(np.arange(len(p))[:, None], ids)


def proof(basis):
    r = W.perceived(E.sensor(10)["pose"], 10, "poor").astype(float)[:2]

    def tryone(pose):
        x = Lift(basis, 2)
        x.consume(pose[:, :824])
        return x.read(np.arange(2)[:, None], np.arange(792)[None]), x.propose(2.0)

    first, s0 = tryone(r)
    modified = r.copy()
    modified[:, 824:] = 0.0
    a, s1 = tryone(modified)
    assert np.array_equal(first, a) and np.array_equal(s0[0], s1[0])
    modified[..., :2] = turn(0.853, modified[..., :2]) + np.array([-10.0, 4.0])
    modified[..., 2] += 0.853
    a, s1 = tryone(modified)
    a[..., :2] = turn(-0.853, a[..., :2] - np.array([-10.0, 4.0]))
    a[..., 2] -= 0.853
    err = float(abs(first - a).max())
    assert np.array_equal(s1[0], s0[0]) and err < 1.0e-9
    return err


@torch.no_grad()
def run(name):
    tic = time.monotonic()
    lut = dct(np.eye(LENGTH), type=2, axis=1, norm="ortho")[:, :512]
    err = proof(lut)
    reach = W.reach()
    subset = E.DEV if name == "dev" else (140, 141, 130, 131)
    queries = W.old_queries() if name == "dev" else X.panel(subset)[0]
    output = dict(rotation=err)
    for grade in ("poor", "clean"):
        records = defaultdict(list)
        for g in subset:
            rows = queries[queries[:, 0] == g, 1:]
            j, s, k, t, c = rows.T
            with np.load(A.FOLDER / f"{grade}-{g}.npz") as primary:
                assert np.array_equal(primary["maze"], 24 * g + j)
                records["maze"].append(primary["maze"])
                raw = E.sensor(g)
                p = W.perceived(raw["pose"], g, grade)
                actual = p[j, s]
                for rank in (256, 512):
                    base = lut[:, :rank]
                    with patch.object(A, "Carry", Lift):
                        cam, port = A.answers(base, p, rows, reach, rank == 512)
                    displacement = l2(cam[:, :2] - actual[:, :2])
                    np.testing.assert_allclose(
                        displacement, primary["dct256_error"], rtol=1.0e-5, atol=1.0e-6
                    )
                    records[f"angle{rank}"].append(
                        np.degrees(np.arccos(np.clip(np.cos(cam[:, 2] - actual[:, 2]), -1.0, 1.0)))
                    )
                    if rank == 512:
                        rate = A.selection(A.retrieve_sector(p, reach), port)
                        records["selected"].append(rate[0])
                    for lens in W.SIGNALS:
                        view = raw[lens][j, s, k]
                        hit = lambda v: A.screen(cam, p[j, t], c, k, view, v)
                        records[f"{lens}{rank}"].append(hit(0.0))
                        if rank == 512:
                            fields = A.support({z: raw[z] for z in ("rgb", lens)}, port, lens)
                            shift = A.recover(fields, rows)
                            records[lens + "live"].append(np.mean([hit(u) for u in shift], axis=0))
                            records[lens + "previous"].append(primary[f"dct256_{lens}_live"].mean(0))
                            records[lens + "file"].append(primary[f"external_{lens}_live"].mean(0))
                            records[lens + "before"].append(primary[f"dct256_{lens}_base"])
            print(name, grade, g, round(time.monotonic() - tic, 2), flush=True)
        d = {k: np.concatenate(v) for k, v in records.items()}
        measure = lambda v: E.interval(v, d["maze"])
        z = output[grade] = dict(
            questions=len(d["maze"]),
            angle256=measure(d["angle256"]),
            angle512=measure(d["angle512"]),
            selected=float(d["selected"].mean()),
        )
        for lens in W.SIGNALS:
            item = lambda key: d[lens + key]
            r = z[lens] = {k: measure(item(k)) for k in ("256", "512", "live", "previous", "file", "before")}
            for k, b in (("gain", "previous"), ("vs_file", "file"), ("correction", "512")):
                r[k] = measure(item("live") - item(b))
            print(
                grade,
                lens,
                "degrees",
                round(z["angle512"][0], 3),
                "cells",
                *(round(r[v][0], 4) for v in ("256", "512", "live", "gain", "vs_file")),
                flush=True,
            )
    (ROOT / f"heading_{name}.json").write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        assert tag in ("dev", "extra")
        run(tag)
