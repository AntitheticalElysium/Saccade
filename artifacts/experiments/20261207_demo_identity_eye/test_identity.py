import unittest

import numpy as np

from .gaze_policy import Deliberate
from .identity import IdentityGuard, TRACK


def actors(p,red,phase=0):
    return dict(pac=p,ghosts=[red,None,None,None],phase=phase,heading=0)


class IdentityTest(unittest.TestCase):
    def test_lost_player_cannot_alias_red_after_a_gap(self):
        track=IdentityGuard(cautious=True)
        none=lambda:[[]]
        track.apply(actors((110,120),(180,120)),none)
        for _ in range(8):
            track.apply(actors(None,(180,120)),none)
        dubious=actors((180,120),(180,120))
        self.assertIsNone(track.apply(dubious,none)["pac"])
        self.assertEqual(track.status,"withheld")

    def test_retains_a_real_continuous_ghost_contact(self):
        track=IdentityGuard(cautious=True)
        none=lambda:[[]]
        track.apply(actors((110,120),(120,120)),none)
        out=track.apply(actors((118,120),(118,120)),none)
        self.assertEqual(out["pac"],(118,120))

    def test_take_a_plausible_alternate_when_labels_conflict(self):
        track=IdentityGuard(cautious=True)
        track.apply(actors((110,120),(180,120)),lambda:[[]])
        p=TRACK.Observation(np.array([[180.,120.],[115.,120.]]),np.array([.75,.20]))
        out=track.apply(actors((180,120),(180,120)),lambda:[[p]])
        self.assertEqual(out["pac"],(115,120))


class DwellTest(unittest.TestCase):
    def test_switches_only_when_the_score_pays_the_switch_cost(self):
        eye=Deliberate(1.6)
        self.assertEqual(eye.choose([.55,.45]),0)
        self.assertEqual(eye.choose([.45,.55]),0)
        self.assertEqual(eye.choose([.20,.80]),1)


if __name__=="__main__":
    unittest.main()
