import unittest

import numpy as np

from .tapes import PLAY, TRACK


def empty():
    return [(TRACK.Observation(np.array([[220.,220.]]),np.array([.2])),)]*5


def state(x=20,phase=0,scared=False):
    return dict(phase=phase,pac=None if x is None else (x,90),ghosts=[(x,70) if x else None]*4,
                frightened=[(140,90)] if scared else [],heading=0)


class TestPresentation(unittest.TestCase):
    def test_confident_absence_ends_hold(self):
        guard=PLAY.DisplayContinuity()
        guard.step(state(),empty)
        absent=TRACK.Observation(np.array([[50.,50.]]),np.array([.001]))
        self.assertIsNone(guard.step(state(None),lambda:[(absent,)]*5)["pac"])

    def test_lost_track_stays_hidden_until_an_observation(self):
        guard=PLAY.DisplayContinuity()
        guard.step(state(),empty)
        for i in range(8):
            result=guard.step(state(None),empty)
            self.assertEqual(result["pac"] is not None,i<3)
        self.assertIsNone(guard.step(state(170),empty)["pac"])
        self.assertIsNotNone(guard.step(state(171),empty)["pac"])

    def test_no_reappearance_of_a_stale_ghost_after_fright(self):
        guard=PLAY.DisplayContinuity()
        guard.step(state(),empty)
        self.assertIsNone(guard.step(state(None,scared=True),empty)["ghosts"][0])
        self.assertIsNone(guard.step(state(180),empty)["ghosts"][0])

    def test_reset_and_respawn_clear_old_location(self):
        guard=PLAY.DisplayContinuity()
        guard.step(state(),empty)
        self.assertEqual(guard.step(state(175,2),empty)["pac"], (20,90))
        self.assertEqual(guard.step(state(175,1),empty)["pac"], (175,90))
        guard.reset()
        self.assertEqual(guard.step(state(50),empty)["pac"],(50,90))

    def test_continue_motion_and_observe_a_real_stop(self):
        guard=PLAY.DisplayContinuity()
        for i in (15,20):
            guard.step(guard.phase_evidence(state(i)),empty)
        self.assertEqual(guard.phase_evidence(state(25,2))["phase"],0)
        self.assertEqual(guard.phase_evidence(state(25,2))["phase"],2)

    def test_large_outlier_cannot_override_a_local_detection(self):
        track=PLAY.DisplayContinuity()
        track.step(state(),empty)
        source=TRACK.Observation(np.array([[25.,90.],[189.,90.]]),np.array([.1,.9]))
        result=track.step(state(189),lambda:[(source,)]*5)
        self.assertEqual(result["pac"],(25,90))
        self.assertIsNone(result["heading"])

    def test_contact_and_tunnel(self):
        track=PLAY.DisplayContinuity()
        near=state()
        near.update(pac=(265,140),ghosts=[(265,140)]*4)
        track.step(near,empty)
        wrapped={**near,"pac":(17,140),"ghosts":[(17,140)]*4}
        read=track.step(wrapped,empty)
        self.assertEqual(read["pac"],(17,140))
        self.assertEqual(read["pac"],read["ghosts"][0])
