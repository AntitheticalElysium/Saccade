"""Extend training with distinct existing TRAIN trajectories. Use no DEV or held probes for this stream."""

import sys, time, json
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
from base30 import D, TR, M, C, SP, T, torch, np, save, sha, GPU, HERE, RUN, OLD

OLDER = C.load
ORDER = T.ordering
FOLDER = RUN / "inputs"
LATER = range(21, 51)
MODES = ("good", "poor", "clean")


def path(g, mode):
    return FOLDER / f"{g}-{mode}.pt"


def prepare(g):
    assert not GPU and (g == 10 or g in LATER)
    import observation29 as O
    import data_view

    FOLDER.mkdir(exist_ok=True)
    rows = D.D.shard("artifacts/maze_v2", g)
    items = []
    assert len(rows) == 24
    for j, x in enumerate(rows):
        assert x["split"] == "train" and x["episode_id"] == f"maze-v2:{g}:{j}"
        geo = x["geometry"]
        q = data_view.retina(x["observations"][..., :3].contiguous()).byte()
        rgb = (
            q.unfold(2, 3, 3)
            .unfold(3, 3, 3)
            .float()
            .mean((-2, -1))
            .round()
            .byte()
            .reshape(1001, 3, 81)
            .transpose(1, 2)
        )
        raw = dict(rgb=rgb.numpy(), correct=SP.point(geo)[..., 3].numpy(), motion=SP.motion(geo).numpy())
        items.append((raw, x["actions_taken"]))
    spec = {}
    for m in MODES:
        leaf = path(g, m)
        if leaf.exists():
            a = read(g, m, 28439)
        else:
            x = [O.build(item, g, j, m) for j, item in enumerate(items)]
            a = {k: torch.stack([v[k] for v in x]) for k in x[0]}
            if g != 10:
                tmp = leaf.with_suffix(".writing")
                with tmp.open("wb") as f:
                    torch.save(
                        dict(inputs=a, g=g, mode=m, program=sha(__file__), sensors=O.settings()), f
                    )
                tmp.replace(leaf)
        if g == 10:
            prev = OLDER(g, m, 28439)
            assert all(torch.equal(prev[k], v) for k, v in a.items())
            spec[m] = "identical"
        else:
            spec[m] = sha(leaf)
    D.D.shard.cache_clear()
    return spec


@lru_cache(maxsize=10)
def read(g, mode, seed):
    if g not in LATER:
        return OLDER(g, mode, seed)
    assert seed == 28439 and mode in MODES
    x = torch.load(path(g, mode), mmap=True, weights_only=True, map_location="cpu")
    assert x["g"] == g and x["mode"] == mode and x["program"] == sha(__file__)
    assert x["sensors"] == C.config_tables()["sources"]
    return x["inputs"]


def extended(spec):
    if not spec.get("extra"):
        return ORDER(spec)
    a = ORDER(dict(spec, groups=120))
    ids = [(g, j, m, 28439) for g in LATER for j in range(24) for m in spec["conditions"]]
    order = np.random.default_rng(3001347).permutation(len(ids))
    b = [[ids[j] for j in order[i : i + 6]] for i in range(0, len(ids), 6)]
    assert len(a) + len(b) == 480 == spec["groups"]
    assert len(set(sum(a + b, []))) == 2880
    return a + b


def bounded(records, *args, **kwargs):
    out = BLOCK(records, *args, **kwargs)
    D.D.shard.cache_clear()
    return out


BLOCK = C.block


@contextmanager
def more():
    with (
        patch.object(C, "load", read),
        patch.object(T, "ordering", extended),
        patch.object(C, "block", bounded),
    ):
        yield


if __name__ == "__main__":
    table = {}
    tic = time.monotonic()
    for g in (10, *LATER):
        table[g] = prepare(g)
        print(g, "complete", round(time.monotonic() - tic, 2), flush=True)
    save("experience", dict(source=sha(__file__), sensors=C.config_tables()["sources"], sets=table))
