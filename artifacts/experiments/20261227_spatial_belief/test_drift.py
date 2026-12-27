"""The drift simulation, held against cases whose answer is known.

    CUDA_VISIBLE_DEVICES= ../../../.venv/bin/python -m pytest -q -c /dev/null --rootdir . -p no:cacheprovider test_drift.py
"""
import numpy as np
import pytest

import drift as D


def walk(kind="maze", n=0, steps=700):
    pose, cells, focal, seen = getattr(D, kind)(n)
    pose = np.concatenate([pose[:, :2], np.unwrap(pose[:, 2])[:, None]], 1)[:steps]
    return np.concatenate([D.turn(pose[:, :2] - pose[0, :2], -pose[0, 2]), pose[:, 2:] - pose[0, 2]], 1), cells[:steps], focal, seen[:steps]


def test_steps_lead_back_to_the_walk():
    pose, *_ = walk()
    at = np.zeros_like(pose)
    for t, u in enumerate(D.between(pose[:-1], pose[1:])):
        at[t + 1] = D.ahead(at[t], u)
    assert np.abs(D.wrap(at - pose)).max() < 1e-6


@pytest.mark.parametrize("kind", ["maze", "rover"])
def test_a_cell_sees_its_own_point(kind):
    """The camera's own cells fall into themselves; for the mazes this is the geometry the corpus records."""
    _, cells, focal, seen = walk(kind)
    c = D.look(focal, cells[::50])
    assert (c == np.arange(81))[seen[::50]].mean() > .999


def test_the_mazes_candidates_are_the_agents_own():
    """The sightings that the simulation finds for a frame are those the agent's memory finds (space.project on the recorded geometry)."""
    import torch
    g, j = np.load(D.Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz")["mazes"][3]
    G = torch.load(D.ROOT / f"artifacts/maze_v2/shard-{int(g):06d}.pt", weights_only=False, mmap=True)["episodes"][int(j)]["geometry"].double()
    pose, cells, focal, _ = D.maze(3)
    for t in (300, 777):
        v, x = G[t, :12].view(3, 4), G[:t - 64, 12:336].view(-1, 81, 4)[..., :3]
        u = torch.einsum("ij,tcj->tci", v[:, :3], x) + v[:, 3]
        col, row = ((u[..., k] / u[..., 2]).floor() for k in (0, 1))
        want = torch.where((u[..., 2] > .05) & (col >= 0) & (col < 9) & (row >= 0) & (row < 9), row * 9 + col, 81.).long().numpy()
        k = t - 64
        lie = D.turn(cells[:k, :, :2], pose[:k, None, 2]) + pose[:k, None, :2]
        got = D.look(focal, np.concatenate([D.turn(lie - pose[t, :2], -pose[t, 2]), cells[:k, :, 2:]], -1))
        assert (got == want).mean() > .999


def test_without_drift_everything_is_exact():
    pose, cells, focal, seen = walk()
    rng, robot = np.random.default_rng(0), (0., 0., 0.)
    steps, hits = D.sensed(pose, robot, rng), D.recognised(pose, 0., rng, "maze")
    hits = [(t, r, D.between(pose[r], pose[t])) for t, r, _ in hits]
    for correct in (0, 1, 2):
        shots, kept, _ = D.filed(steps, hits, robot, correct, [650])
        assert len(kept) == len(hits) and np.abs(D.wrap(shots[650] - pose[:651])).max() < 1e-6
    x = D.fitted(pose[:651] + 0., steps[:650], [h for h in hits if h[0] <= 650], (.02, .02, 1.))
    assert np.abs(x - pose[:651]).max() < 1e-6
    a = D.asked(650, pose, cells, seen, focal, pose)
    assert a[1].any() and all((p == q).all() for p, q in zip(a, D.asked(650, pose, cells, seen, focal, shots[650])))


def test_the_fit_repairs_a_bent_path():
    """With good recognitions, fitting everything brings the whole past back near the truth from far off; correcting the present leaves the past as it was filed."""
    pose, *_ = walk("maze", 0, 1001)
    rng, robot = np.random.default_rng(1), D.ROBOTS["poor"]
    steps, hits = D.sensed(pose, robot, rng), D.recognised(pose, 0., rng, "maze")
    blind, (now, kept, _) = D.filed(steps, hits, robot, 0, [1000])[0][1000], D.filed(steps, hits, robot, 1, [1000])
    fit = D.fitted(now[1000], steps, kept, robot)
    off = lambda x: np.linalg.norm(x[:, :2] - pose[:, :2], axis=1).mean()
    print(off(blind), off(now[1000]), off(fit))
    assert off(fit) < off(now[1000]) < off(blind)


def test_nothing_filed_is_touched():
    pose, *_ = walk("maze", 0, 1001)
    rng, robot = np.random.default_rng(1), D.ROBOTS["poor"]
    steps, hits = D.sensed(pose, robot, rng), D.recognised(pose, 0., rng, "maze")
    a, b = D.filed(steps, hits, robot, 1, [500, 1000])[0].values()
    assert np.array_equal(a, b[:501])
    a, b = D.filed(steps, hits, robot, 2, [500, 1000])[0].values()
    assert not np.array_equal(a, b[:501])


def test_a_mistake_is_refused_and_a_lost_agent_recovers():
    pose, *_ = walk("maze", 0, 1001)
    rng, robot = np.random.default_rng(2), D.ROBOTS["good"]
    steps, hits = D.sensed(pose, robot, rng), D.recognised(pose, 0., rng, "maze")
    lie = [(t, r + 40, w) if i == 5 else (t, r, w) for i, (t, r, w) in enumerate(hits)]
    assert lie[5][0] not in [k[0] for k in D.filed(steps, lie, robot, 1, [1000])[1]]
    t0 = hits[30][0]
    steps[t0 - 2] += (6., 3., 1.)                                        # it is carried off without feeling it
    at = D.filed(steps, hits, robot, 1, [t0 + 5, 1000])[0]
    assert np.linalg.norm(at[1000][-1, :2] - pose[1000, :2]) < 1.5
