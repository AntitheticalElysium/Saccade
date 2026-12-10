"""The demo display shows what the readers find, in the remake's own drawing, and nothing else."""

import importlib
import os
import shutil

import numpy as np
import pytest

from artifacts.pacman_display.remake import CACHE
from artifacts.pacman_display.state import DOWN, K, LEFT, PAD, RIGHT, UP, Scene


def reading(pac=None, heading=None, ghosts=(None,) * 4, phase=0, lives=2, pellets=None, frightened=(), fruit=None):
    return dict(pac=pac, heading=heading, ghosts=list(ghosts), frightened=list(frightened), phase=phase, lives=lives,
                pellets=np.ones(244, bool) if pellets is None else pellets, fruit=fruit)


def test_scene_positions_score_and_facing():
    s = Scene(level=2, score=340)
    first = s.step(reading(pac=(100.2, 50.0), ghosts=[(60.0, 40.0), None, None, None]))
    assert first["pac"] == [68, 50] and first["ghosts"][0] == [28, 40, LEFT] and first["score"] == 340
    moved = s.step(reading(pac=(106.0, 50.0), ghosts=[(60.0, 47.0), None, None, None]), reward=10)
    assert moved["dir"] == RIGHT and moved["steps"] == 6 and moved["ghosts"][0][2] == DOWN and moved["score"] == 350
    assert s.step(reading(pac=(106.0, 44.0), heading=LEFT))["dir"] == LEFT        # the heading head wins
    assert s.step(reading(pac=(106.0, 38.0)))["dir"] == UP                         # then his own motion
    assert s.step(reading(pac=(106.0, 38.0)))["dir"] == UP                         # standing still keeps it
    assert s.high == 350 and s.step(reading(pac=None))["pac"] is None              # no Pac-Man shown when none is read


def test_scene_tunnel_clocks_and_levels():
    s = Scene(level=1, score=0)
    s.step(reading(pac=(PAD + 222.0, 140.0)))
    wrap = s.step(reading(pac=(PAD + 2.0, 140.0)))
    assert wrap["dir"] == RIGHT and wrap["steps"] == 4
    assert [s.step(reading(pac=(40.0, 40.0), phase=2))["t"] for _ in range(3)] == [0, K, 2 * K]
    assert s.step(reading(phase=2))["pac"] == [8, 40]                             # the dying Pac-Man stays put
    s.step(reading(phase=3))
    assert s.step(reading(phase=1))["level"] == 2 and s.step(reading(phase=0))["t"] == 0


def test_pellet_sites_are_distinct():
    readers = importlib.import_module("artifacts.pacman_display.readers")
    cell, slot, dots = readers.pellet_sites()
    assert dots == 240 and len({(int(c), int(s)) for c, s in zip(cell, slot)}) == 244


@pytest.mark.skipif(not (shutil.which("node") and os.path.exists("/usr/bin/chromium") and (CACHE / "game").exists()),
                    reason="needs node, Chromium and the remake's checkout")
def test_remake_draws_exactly_the_state():
    from artifacts.pacman_display.remake import Remake
    J = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.judge")
    r = Remake(1, 0)
    try:
        pellets = "1" * 10 + "0" + "1" * 233
        state = dict(phase=0, t=0, level=1, lives=2, score=1230, high=5000, pellets=pellets, pac=[112, 212], dir=LEFT,
                     steps=3, ghosts=[[60, 92, RIGHT], None, None, [180, 236, UP]], frightened=[], frames=12, fruit=None)
        a, b = r.draw(state), r.draw(state)
        assert np.array_equal(a, b)                                     # drawing never advances the game
        dim = r.draw(dict(state, actor_alpha=[.36,.36,1,1,1]))
        assert (dim[202:222,102:123] != a[202:222,102:123]).any()
        assert (dim[82:102,50:71] != a[82:102,50:71]).any()
        assert np.array_equal(r.draw(state), a)                        # alpha is scoped to one actor and draw
        f = np.pad(a, ((0, 0), (PAD, PAD), (0, 0)))
        x, y, _ = J.pacman(f)
        assert abs(x - PAD - 112) <= 1 and abs(y - 212) <= 1
        found = lambda name: J.blobs(J.near(f[24:272, PAD:PAD + 224], J.COLOURS[name], J.TOL[name]), 30, PAD, 24)
        assert found("blinky") and not found("pinky") and not found("inky") and found("clyde")
        seen = J.pellet_states(f)
        assert seen[10] == 0 and seen[11] == 1 and (seen[240:] == 1).all()
        ready = np.pad(r.draw(dict(state, phase=1)), ((0, 0), (PAD, PAD), (0, 0)))
        assert J.near(ready[160:168, PAD:PAD + 224], (255, 255, 0), 40).sum() > J.near(f[160:168, PAD:PAD + 224], (255, 255, 0), 40).sum() + 50
    finally:
        r.close()


def test_held_input_and_focus_loss():
    pg = pytest.importorskip("pygame")
    from artifacts.pacman_display.__main__ import Controls
    controls = Controls()
    controls.event(pg.event.Event(pg.KEYDOWN, key=pg.K_LEFT))
    controls.event(pg.event.Event(pg.KEYDOWN, key=pg.K_w))
    assert controls.command == 1
    controls.event(pg.event.Event(pg.KEYUP, key=pg.K_w))
    assert controls.command == 2
    controls.event(pg.event.Event(pg.WINDOWFOCUSLOST))
    assert controls.command == 0
