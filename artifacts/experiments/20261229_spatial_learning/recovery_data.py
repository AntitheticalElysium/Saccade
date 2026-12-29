"""Additional observed motion only. No labels or estimates of how well it performs."""

from base29 import torch, np, sha, save, HERE, RUN
from unittest.mock import patch
import observation29 as O
from pathlib import Path


def end(g, j):
    return (350, 650)[(j // 2 + g) % 2] if g in (138, 139) else 500


original = O.motion


def motion(d, g, j, mode, seed=28439):
    assert mode == "regain" and g in (136, 137, 138, 139)
    bad = original(d, g, j, "poor", seed)
    bad[end(g, j) + 1 :] = d[end(g, j) + 1 :]
    return bad


def prepare():
    verified = {}
    for g in (136, 137, 138, 139):
        O.cache(g, "poor")
        with patch.object(O, "motion", motion):
            O.cache(g, "regain")
        a, b = [
            torch.load(O.dest(g, k), map_location="cpu", weights_only=True, mmap=True)["data"]
            for k in ("poor", "regain")
        ]
        expected = O.senses(g)
        for j in range(24):
            n = end(g, j) + 1
            for key in a:
                assert torch.equal(a[key][j, :n], b[key][j, :n]), (g, j, key)
            assert torch.equal(b["step"][j, n:], torch.from_numpy(expected[j][0]["motion"][n:]))
            assert not torch.equal(b["step"][j, n:], a["step"][j, n:])
        verified[g] = dict(
            boundaries=[end(g, j) for j in range(24)],
            digests={k: sha(O.dest(g, k)) for k in ("poor", "regain")},
        )
    save("shared_paths", dict(cases=verified, code=sha(__file__)))


if __name__ == "__main__":
    prepare()
