"""Regression tests for the current renderer-only actor recovery."""
import unittest

import numpy as np

from .display_recovery import Recovery
from .samples import T


class TestDisplayRecovery(unittest.TestCase):
    def setUp(self):
        self.recovery = Recovery()

    def frame(self, pac=(72,100), ghost=None, phase=0, frightened=(), evidence=None):
        row = dict(phase=phase,pac=pac,ghosts=[ghost,None,None,None],frightened=frightened,heading=1)
        quiet = ((),)*5
        return self.recovery.step(row, lambda: quiet if evidence is None else evidence)

    def test_disputed_ghost_cannot_reappear_on_player(self):
        self.frame(ghost=(144,100))
        for _ in range(8):
            self.assertIsNone(self.frame()["ghosts"][0])
        for _ in range(4):
            self.assertIsNone(self.frame(ghost=(73,100))["ghosts"][0])
        returned = self.frame(ghost=(96,100))
        self.assertEqual(returned["ghosts"][0], (96,100))
        self.assertEqual(returned["bridge_alpha"][1], .30)

    def test_continuous_contact_and_death_stay_visible(self):
        self.frame(ghost=(89,100))
        row = self.frame(ghost=(81,100))
        self.assertEqual(row["ghosts"][0], (81,100))
        row = self.frame(ghost=(73,100),phase=2)
        self.assertEqual(row["pac"], (72,100))
        self.assertEqual(row["ghosts"][0], (73,100))
        self.assertEqual(row["phase"], 2)

    def test_faint_hold_has_a_time_limit(self):
        self.frame()
        found_elsewhere = T.TRACK.Observation(np.array([[125,110]]),np.array([.80]))
        options = ((found_elsewhere,), (), (), (), ())
        first = self.frame(pac=None,evidence=options)
        second = self.frame(pac=None,evidence=options)
        self.assertEqual(first["pac"], (72,100))
        self.assertEqual(second["pac"], (72,100))
        self.assertGreater(first["bridge_alpha"][0], second["bridge_alpha"][0])
        self.assertIsNone(self.frame(pac=None,evidence=options)["pac"])
        self.assertEqual(self.frame(pac=(125,110))["bridge_alpha"][0], .30)

    def test_frightened_transition_does_not_bypass_continuity(self):
        self.frame(ghost=(100,150))
        confirmed = T.TRACK.Observation(np.array([[144,154]]),np.array([.80]))
        options = ((), (confirmed,), (), (), ())
        self.frame(ghost=None,frightened=[(110,150)])
        held = self.frame(ghost=None,evidence=options)
        self.assertEqual(held["ghosts"][0], (100,150))
        self.assertIsNone(self.frame(ghost=(144,154),frightened=[(110,150)])["ghosts"][0])
