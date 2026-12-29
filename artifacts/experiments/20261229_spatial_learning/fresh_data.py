"""Adapting a new observation stream to the frozen staged APIs. No writes to any original data path."""

import json
import sys
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager
from unittest.mock import patch
from base29 import D, TR, SP, torch, np, sha, RUN, HERE, save
import core29 as C
import evaluate29 as E
from new_maze import material, sha0, expected

GROUPS = range(202, 210)
MODES = ("poor", "good", "clean", "gain", "yaw")
DRAW = 210819
DRIFT = 608243
ROOT = RUN / "fresh"
LEGACY = C.record
SOURCE = C.load
QUESTIONS = E.panel


def stamp(g, j):
    f, r, c, d = material(g, j)
    a = json.loads(d.read_text())
    assert a["g"] == g and a["j"] == j and a["versions"] == sha0()
    assert "llvmpipe" in a["device"].lower()
    return a


@lru_cache(maxsize=6)
def episode(g, j):
    test = g == 2 and j == 0
    assert test or g in GROUPS
    src = stamp(g, j)
    with np.load(material(g, j)[1]) as raw:

        def get(k):
            return raw[f"{j}_{k}"]

        motion = SP.camera(
            get("cam").astype(float),
            get("rot").reshape(-1, 3, 3),
            get("depth").reshape(1001, 81).astype(float),
            32 / np.tan(np.radians(40)),
            32.0,
            7,
        )
        no = torch.zeros(1000, dtype=torch.bool)
        data = dict(
            observations=torch.from_numpy(get("image")),
            actions_taken=torch.from_numpy(get("action").astype(np.int64)),
            rewards=torch.from_numpy(get("reward")),
            terminated=no,
            truncated=no.clone(),
            geometry=torch.from_numpy(motion),
            asked=torch.from_numpy(get("colours")[get("goal")]),
            size=int(get("size")),
            split="dev" if test else "independent",
            episode_id=f"maze-v2:{g}:{j}",
        )
        assert int(get("seed")) == src["seed"] and get("image").shape == (1001, 63, 63, 4)
    assert data["size"] == (9 if (g + j) % 2 == 0 else 15)
    return data


def record(g, j):
    if g == 2 and j != 0:
        return LEGACY(g, j)
    item = episode(g, j)
    seed = 831 if g == 2 else DRAW
    pri = D.fixation_prior(np.random.default_rng([seed, g, j]), (1001,))
    ep = D.Episode("private", g, j, 1000, item["episode_id"])
    lines = [(0, 1, t, int(a), int(b)) for t, (a, b) in enumerate(pri)]
    with patch.object(D, "episode_fields", lambda e: item):
        return TR.tensors(D.gather([ep], [lines], None), "cpu")


def sites(g, j, old=False):
    if g == 2 and j != 0:
        return QUESTIONS(g, j)
    with np.load(material(g, j)[2]) as c:
        t = c["t"].reshape(-1, 81)[:, 0]
        label = c["label"].reshape(-1, 81)
        kind = c["kind"].reshape(-1, 81)
    assert t.shape == (48,) and (np.diff(t) > 0).all()
    if old:
        return t, label, kind
    hot = sorted(np.argsort(-(label == 4).sum(1), kind="stable")[:8])
    ordinary = np.random.default_rng([23472, g, j]).choice(np.arange(8, 1001), 8, replace=False)
    return np.r_[t[hot], ordinary].astype(int), label[hot], kind[hot]


def path(g, mode):
    return ROOT / f"observed-{g}-{mode}.pt"


@lru_cache(maxsize=8)
def read(g, mode, seed):
    if g == 2:
        assert seed == 28439
    else:
        assert g in GROUPS and seed == DRIFT
    data = torch.load(path(g, mode), map_location="cpu", weights_only=True, mmap=True)
    assert data["source"] == C.config_tables()["sources"] and data["inputs"] == sha(__file__)
    assert data["g"] == g and data["mode"] == mode and data["seed"] == seed
    z = data["rows"]
    # Calibration replay swaps exactly one original sample, leaving its original partner for precision.
    if g == 2:
        real = SOURCE(g, mode, seed)
        return {k: torch.cat([v, real[k][1:]]) for k, v in z.items()}
    assert all(len(v) == 24 for v in z.values())
    return z


@contextmanager
def use():
    with (
        patch.object(C, "record", record),
        patch.object(C, "load", read),
        patch.object(E, "panel", sites),
    ):
        yield
