from importlib import import_module
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .samples import T,OUT
from .online import OnlineReader
from .smooth import GhostMotion


class Sink:
    def draw(self, row):
        return row


class TestResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.reader=T.PLAY.load_reader(T.READER)
        cls.phase=T.SUP/"phase-reader.pt"
        cls.package=OUT/"response.pt"

    def test_reset_erases_all_evidence(self):
        tape=np.load(T.OUT/"tape0.npz")
        net=OnlineReader(self.reader,self.phase,self.package)
        p=torch.from_numpy(tape["p"][:24])
        h=torch.from_numpy(tape["h"][:24])
        net.reset(p[:19])
        expected=net.observe(p[19],h[19])
        for i in range(20,len(p)):
            net.observe(p[i],h[i])
        net.reset(p[:19])
        actual=net.observe(p[19],h[19])
        np.testing.assert_array_equal(expected[0],actual[0])
        self.assertEqual(expected[1],actual[1])

    def test_bundle_rejects_other_reader(self):
        wrong=SimpleNamespace(bundle_sha256="wrong")
        with self.assertRaisesRegex(ValueError,"matching"):
            OnlineReader(wrong,self.phase,self.package)

    def test_track_filter_does_not_bridge_missing_detections(self):
        filt=GhostMotion()
        def update(p):
            return filt.update(dict(phase=0,ghosts=[p]*4))["ghosts"][0]
        self.assertEqual(update((80,60)),(80,60))
        self.assertAlmostEqual(update((94,60))[0],88)
        self.assertIsNone(update(None))
        self.assertEqual(update((120,60)),(120,60))

    def test_actual_display_replays_batched_decisions(self):
        tape=np.load(T.OUT/"tape0.npz")
        truth=np.load(OUT/"tracks_response_onset_mix_middle_slew_0.npz")
        display=T.VIEW.display_class("latent",self.phase,True,False,self.package)(
            self.reader,Sink(),1,supplement=T.PLAY.Supplement(self.reader,T.SUP/"hidden-reader.pt"),
            tracks=T.PLAY.ActorTracks())
        display.recovery = None
        world=SimpleNamespace(score=0,initial_tokens=torch.from_numpy(tape["initial"]).reshape(81,16))
        display.reset(world)
        positions=[]
        for t,(p,h,r) in enumerate(zip(tape["p"],tape["h"],tape["reward"],strict=True)):
            display.render(torch.from_numpy(p),float(r),torch.from_numpy(h))
            state=display.frame
            self.assertEqual(state["phase"],truth["phase"][t+1])
            points=[state["pac"],*state["ghosts"]]
            positions.append([(q[0]+32,q[1]) if q is not None else (np.nan,np.nan) for q in points])
        xy=np.asarray(positions)
        expected=truth["xy"][1:]
        common=np.isfinite(xy[...,0]) & np.isfinite(expected[...,0])
        active=truth["phase"][1:]==0
        np.testing.assert_array_equal(np.isnan(xy[active]),np.isnan(expected[active]))
        self.assertLessEqual(float(abs(xy-expected)[common].max()),1.01)


if __name__=="__main__":
    unittest.main()
