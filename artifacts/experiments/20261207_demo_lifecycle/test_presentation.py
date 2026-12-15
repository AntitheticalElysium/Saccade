import unittest

from artifacts.pacman_display.state import Scene

from .presentation import ACTIVE, DEATH, GAME_OVER, READY, Lifecycle


def read(phase, life=2, pac=(108,110), ghost=(112,110), frightened=()):
    return dict(phase=phase,lives=life,pac=pac,heading=3,ghosts=[ghost,None,None,None],
                frightened=list(frightened),pellets=[True]*244,fruit=None)


class PresentationTest(unittest.TestCase):
    def test_overlap_and_frightened_capture_do_not_create_a_death(self):
        adapter=Lifecycle()
        adapter.update(read(ACTIVE))
        for _ in range(4):
            state=adapter.update(read(ACTIVE,pac=(112,110),ghost=(112,110),frightened=[(112,110)]))
            self.assertEqual(state["phase"],ACTIVE)
            self.assertEqual(state["lives"],2)

    def test_death_holds_position_and_clock_across_one_contradictory_frame(self):
        adapter=Lifecycle()
        scene=Scene(1,0)
        scene.step(adapter.update(read(ACTIVE)))
        scene.step(adapter.update(read(DEATH,pac=(110,110))))
        one=scene.step(adapter.update(read(DEATH,pac=(120,190))))
        two=scene.step(adapter.update(read(ACTIVE,pac=(163,174))))
        three=scene.step(adapter.update(read(DEATH,pac=(183,174))))
        self.assertEqual([r["phase"] for r in (one,two,three)],[DEATH]*3)
        self.assertEqual([r["pac"] for r in (one,two,three)],[[78,110]]*3)
        self.assertEqual([r["t"] for r in (one,two,three)],[0,6,12])

    def test_only_confirmed_ready_charges_a_displayed_life(self):
        adapter=Lifecycle()
        adapter.update(read(ACTIVE))
        for _ in range(5):
            self.assertEqual(adapter.update(read(DEATH,life=1))["lives"],2)
        self.assertEqual(adapter.update(read(READY))["lives"],2)
        self.assertEqual(adapter.update(read(READY))["lives"],1)
        for _ in range(5):
            self.assertEqual(adapter.update(read(READY))["lives"],1)
        for _ in range(5):
            self.assertEqual(adapter.update(read(ACTIVE,life=1))["lives"],1)

    def test_native_terminal_controls_game_over(self):
        adapter=Lifecycle()
        adapter.update(read(ACTIVE))
        self.assertEqual(adapter.update(read(GAME_OVER))["phase"],ACTIVE)
        self.assertEqual(adapter.update(read(GAME_OVER))["phase"],ACTIVE)
        self.assertEqual(adapter.update(read(ACTIVE),terminal=True)["phase"],GAME_OVER)

    def test_trailing_death_read_cannot_charge_a_second_life_before_play(self):
        adapter=Lifecycle()
        for phase in (ACTIVE,DEATH,DEATH,READY,READY):
            state=adapter.update(read(phase))
        self.assertEqual(state["lives"],1)
        for _ in range(42):
            self.assertEqual(adapter.update(read(DEATH))["phase"],READY)
        for phase in (ACTIVE,ACTIVE,DEATH,DEATH,READY,READY):
            state=adapter.update(read(phase))
        self.assertEqual(state["lives"],0)


if __name__=="__main__":
    unittest.main()
