"""Check display input and presentation while a world step is outstanding."""
import os
from threading import Event
from time import perf_counter
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .actor_bridge import ActorBridge
from .actor_evidence import Capture
from .player_track import ActorTracks, Observation, PlayerTrack, distance
from .play import Display, GAZE_GLIDE, Loop, Controls, image_rect, opening_episode, pg
from .temporal_noise import PhysicalNoise


class NoiseTest(unittest.TestCase):
    def test_correlation_leaves_nonphysical_draws_and_seed_progress_unchanged(self):
        standard, adjusted = [torch.Generator().manual_seed(741) for _ in range(2)]
        noise = PhysicalNoise()

        def native(_den, _shapes, _action, _memory, _fix, _cache, _cfg, gen):
            return [torch.randn((2, 1, n), generator=gen) for n in (16, 8, 16, 8, 32)]

        args = (None,)*7
        a = native(*args, standard)
        b = noise.sample(native, *args, adjusted)
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        expected = native(*args, standard)
        next_frame = noise.sample(native, *args, adjusted)
        for i,(x,y) in enumerate(zip(expected,next_frame,strict=True)):
            value = .96*a[i] + noise.innovation*x if i<2 else x
            torch.testing.assert_close(y,value,atol=0,rtol=0)
        self.assertTrue(torch.equal(standard.get_state(),adjusted.get_state()))


class ControlsTest(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pg.display.init()
        self.screen = pg.display.set_mode((80, 80))

    def tearDown(self):
        pg.quit()

    def test_latest_held_then_release_on_focus_loss(self):
        ctrl = Controls()
        for key in (pg.K_LEFT, pg.K_UP):
            ctrl.event(pg.event.Event(pg.KEYDOWN, key=key))
        self.assertEqual(ctrl.take()[0], 1)
        ctrl.event(pg.event.Event(pg.KEYUP, key=pg.K_UP))
        self.assertEqual(ctrl.take()[0], 2)
        ctrl.event(pg.event.Event(pg.WINDOWFOCUSLOST))
        self.assertEqual(ctrl.take()[0], 0)

    def test_fast_tap_survives_until_one_model_step(self):
        ctrl = Controls()
        ctrl.event(pg.event.Event(pg.KEYDOWN, key=pg.K_RIGHT))
        ctrl.event(pg.event.Event(pg.KEYUP, key=pg.K_RIGHT))
        self.assertEqual(ctrl.take()[0], 4)
        self.assertEqual(ctrl.take()[0], 0)
        ctrl.event(pg.event.Event(pg.KEYDOWN, key=pg.K_UP))
        ctrl.event(pg.event.Event(pg.WINDOWFOCUSLOST))
        self.assertEqual(ctrl.take()[0], 0)

    def test_slow_clock_dispatches_new_direction_when_idle(self):
        app = Loop(None, None, self.screen, 6, False)
        app.due, app.last_sent_at = 10. + app.period, 10.
        self.assertFalse(app.ready_to_step(10.12))
        app.controls.event(pg.event.Event(pg.KEYDOWN, key=pg.K_RIGHT))
        self.assertFalse(app.ready_to_step(10.08))
        self.assertTrue(app.ready_to_step(10.12))
        self.assertEqual(app.controls.take()[0], 4)
        self.assertFalse(app.ready_to_step(10.12))

    def test_availability_and_gaze_glide_are_independent_of_sampling(self):
        d = Display(None, None, 1)
        d.frame = np.zeros((288, 224, 3), np.uint8)
        d.last_fix, d.fix, d.fix_since = (1, 2), (5, 6), 0.
        self.assertEqual(d.gaze_at(GAZE_GLIDE/2), (3, 4))
        self.assertEqual(d.gaze_at(GAZE_GLIDE*2), d.fix)
        self.assertFalse(np.array_equal(d.pixels(True), d.frame))


    def test_image_preserves_aspect_in_a_wide_window(self):
        r = image_rect((1920, 1080), (224, 288))
        self.assertAlmostEqual(r.width / r.height, 224 / 288, places=2)
        self.assertEqual(r.centerx, 960)
        self.assertLess(r.height, 1080)

    def test_opening_uses_first_active_frame_of_level_one(self):
        from unittest.mock import patch
        from . import play

        episodes = [SimpleNamespace(T=5), SimpleNamespace(T=5)]
        actual = [[2] * 6, [1] * 6]
        fields = [
            dict(stratum="complete", level=levels, game_state=[5, 1, 1, 0, 0, 0], rewards=[0, 0, 0, 10, 0])
            for levels in actual
        ]
        with patch.object(play.D, "episode_fields", lambda ep: fields[0 if ep is episodes[0] else 1]):
            self.assertEqual(opening_episode(episodes), (1, 4))

    def test_step_mode_advances_once_per_direction_press(self):
        calls,shown=[],[]
        deadline = perf_counter() + 5

        class World:
            terminal=False

            def advance(self, command):
                calls.append(command)
                return None,(2,3),.01

        class Display:
            frame=np.zeros((288,224,3),np.uint8)

            def reset(self, world):
                pass

            def advance(self, obs, fix):
                shown.append(fix)

            def pixels(self, gaze):
                return self.frame

        class Replay(Loop):
            stage=0
            idle_polls=0

            def poll(self):
                if perf_counter() > deadline:
                    raise TimeoutError("Step mode did not deliver the queued inputs")

                def press(key, mod=0):
                    pg.event.post(pg.event.Event(pg.KEYDOWN,key=key,mod=mod))

                if self.world is not None and self.stage==0:
                    press(pg.K_TAB)
                    press(pg.K_LEFT)
                    self.stage=1
                elif self.stage==1 and self.future is not None:
                    # Release before the worker is ever asked to consume this tap.
                    press(pg.K_RIGHT)
                    pg.event.post(pg.event.Event(pg.KEYUP,key=pg.K_RIGHT))
                    self.stage=2
                elif self.stage==2 and self.tick==2:
                    press(pg.K_UP)
                    self.stage=3
                elif self.stage==3 and self.tick>=3:
                    press(pg.K_PERIOD)
                    press(pg.K_PERIOD, pg.KMOD_SHIFT)
                    press(pg.K_UP)  # Holding or repeating the same press gives no extra step.
                    self.idle_polls += 1
                    if self.idle_polls == 8:
                        pg.event.post(pg.event.Event(pg.QUIT))
                super().poll()

        app=Replay(World,Display(),self.screen,600,True,paused=True)
        app.live()
        self.assertEqual(calls,[2,4,1])
        self.assertEqual(shown,[(2,3)]*3)
        self.assertIsNone(app.controls.tap)

    def test_only_distant_returns_fade_and_reset_clears_history(self):
        from .reappearance import Reappearance

        view=Reappearance()
        def scene(pac, ghost=(90,100), phase=0):
            return view.apply(dict(pac=pac,ghosts=[ghost,None,None,None],phase=phase),{})

        self.assertEqual(scene((80,100)),{})
        self.assertEqual(scene(None),{})
        self.assertEqual(scene((95,100)),{})
        self.assertEqual(scene(None),{})
        self.assertEqual(scene((200,100))["actor_alpha"],[.36,1.,1.,1.,1.])
        self.assertEqual(scene((203,100))["actor_alpha"],[.70,1.,1.,1.,1.])
        self.assertEqual(scene((207,100)),{})
        view.reset()
        self.assertEqual(scene((60,100)),{})

    def test_paused_restart_and_gaze_while_step_in_flight(self):
        release = Event()
        in_flight = Event()
        calls, painted = [], []

        class World:
            terminal = False

            def advance(self, cmd):
                calls.append(cmd)
                in_flight.set()
                if not release.wait(2):
                    raise RuntimeError("The UI did not process input during the outstanding step")
                return SimpleNamespace(), (2, 3), .02

        class Display:
            frame = None

            def reset(self, world):
                self.frame = np.zeros((288, 224, 3), np.uint8)
                painted.append(("reset", 0))

            def advance(self, obs, fix):
                painted.append(("stale step", fix))

            def pixels(self, gaze):
                painted.append(("paint", gaze))
                return self.frame

        class Replay(Loop):
            events_sent = False

            def poll(self):
                if in_flight.is_set() and not self.events_sent:
                    for key in (pg.K_SPACE, pg.K_g, pg.K_r):
                        pg.event.post(pg.event.Event(pg.KEYDOWN, key=key))
                    self.events_sent = True
                    super().poll()
                    self.assert_after_poll()
                    release.set()
                elif painted.count(("reset", 0)) == 2:
                    pg.event.post(pg.event.Event(pg.QUIT))
                    super().poll()

            def assert_after_poll(self):
                assert self.paused and self.gaze and self.reset

        app = Replay(World, Display(), self.screen, 10, False)
        app.live()
        self.assertEqual(len(calls), 1)
        paints = [v for k, v in painted if k == "paint"]
        self.assertFalse(paints[0])
        self.assertTrue(paints[-1])
        self.assertEqual(sum(k == "reset" for k, _ in painted), 2)
        self.assertFalse(any(k == "stale step" for k, _ in painted))


class BridgeTest(unittest.TestCase):
    def test_does_not_propagate_predictions_or_carry_across_modes(self):
        track = ActorBridge(2, motion=True)

        def read(x, phase=0, frightened=()):
            return dict(pac=x, ghosts=[x, None, None, None], phase=phase, frightened=frightened)

        for x in ((100, 110), (104, 110)):
            track.step(read(x))
        first = track.step(read(None))
        self.assertEqual(first["pac"], (104, 110))
        self.assertEqual(first["ghosts"][0], (108, 110))
        self.assertEqual(track.step(read(None))["ghosts"][0], (112, 110))
        self.assertIsNone(track.step(read(None))["pac"])
        for x in ((100, 110), (104, 110)):
            track.step(read(x))
        self.assertIsNone(track.step(read(None, frightened=[(104, 110)]))["ghosts"][0])
        self.assertIsNone(track.step(read(None))["pac"])


class EvidenceTest(unittest.TestCase):
    def test_capture_uses_final_conditioned_pass_and_keeps_output(self):
        den = SimpleNamespace(out=[torch.nn.Identity()])

        def sampler(model):
            for i in range(9):
                result = model.out[0](torch.full((1, 1, 81, 2), float(i)))
            return result

        cfg = {"edm": {"shortcut": {"k_max": 8}, "sampler": {"steps": 4}}}
        captured = Capture()
        result = captured.sample(sampler, den, cfg=cfg, guided=True)
        torch.testing.assert_close(captured.physical, torch.full((81, 2), 6.))
        torch.testing.assert_close(result, sampler(den))
        self.assertEqual(len(den.out[0]._forward_pre_hooks), 0)


class TrackingTest(unittest.TestCase):
    @staticmethod
    def scene(pac, red, pink, phase=0):
        return dict(pac=pac, ghosts=[red,pink,None,None], phase=phase, frightened=[])

    def test_selects_nearby_observation_instead_of_remote_peak(self):
        track=PlayerTrack()
        track.step((50,100), 0, lambda: [])
        peaks=Observation(np.array([[130,100],[57,100]]), np.array([.75,.17]))
        self.assertEqual(track.step((130,100),0,lambda:[peaks]), (57,100))
        self.assertEqual(track.status,"alternate")

    def test_does_not_reacquire_remote_ghost_on_top_of_player(self):
        tracks=ActorTracks()
        empty=lambda:[[] for _ in range(5)]
        tracks.step(self.scene((130,100),(50,100),None),empty)
        wrong=self.scene((131,100),(131,100),None)
        self.assertEqual(tracks.step(wrong,empty)["ghosts"][0],(50,100))
        for _ in range(3):
            self.assertIsNone(tracks.step(wrong,empty)["ghosts"][0])

    def test_keeps_real_collision_and_changes_after_restart(self):
        tracks=ActorTracks()
        empty=lambda:[[] for _ in range(5)]
        tracks.step(self.scene((126,100),(120,100),None),empty)
        self.assertEqual(tracks.step(self.scene((127,100),(127,100),None),empty)["ghosts"][0],(127,100))
        for _ in range(2):
            tracks.step(self.scene(None,None,None,phase=2),empty)
        self.assertEqual(tracks.step(self.scene((50,50),(200,90),None),empty)["ghosts"][0],(200,90))

    def test_only_reassigns_observed_two_way_exchange(self):
        tracks=ActorTracks()
        empty=lambda:[[] for _ in range(5)]
        tracks.step(self.scene((130,100),(50,100),(100,100)),empty)
        swapped=tracks.step(self.scene((132,100),(103,100),(53,100)),empty)
        self.assertEqual(swapped["ghosts"][:2],[(53,100),(103,100)])
        self.assertEqual(tracks.swaps,1)

    def test_only_tunnel_row_wraps_at_offscreen_exits(self):
        self.assertEqual(distance((17,140),(270,140)),3.)
        self.assertEqual(distance((17,100),(270,100)),253.)


if __name__ == "__main__":
    unittest.main()
