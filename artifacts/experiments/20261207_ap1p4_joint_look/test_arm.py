import contextlib
import importlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .look import LookHead
from . import train as arm


class LookTokenTest(unittest.TestCase):
    def test_per_window_credit_and_trainable_query(self):
        torch.manual_seed(197)
        look = LookHead(20)
        windows = torch.randn(4,49,20)
        target = torch.randn(4,49,2)
        opt = torch.optim.AdamW(look.parameters(),lr=.01)
        old = look.query.detach().clone()
        self.assertEqual(look(windows).shape, (4,49,2))
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            ((look(windows)-target)**2).mean().backward()
            opt.step()
        self.assertFalse(torch.equal(old,look.query))
        self.assertIsNone(windows.grad)

    def test_no_cross_stream_attention(self):
        torch.manual_seed(42)
        look=LookHead(20).eval()
        torch.nn.init.normal_(look.head[-1].weight)
        a,b=torch.randn(2,49,20),torch.randn(2,49,20)
        b[0]=a[0]
        torch.testing.assert_close(look(a)[0],look(b)[0],atol=0,rtol=0)


class ScheduleTest(unittest.TestCase):
    def test_review_boundary_preserves_full_budget(self):
        for budget in (5000,6000):
            cfg=arm.recipe(budget,"look")
            total=cfg["p1"]["frames"]
            stride=total*cfg["p1"]["checkpoint_every_fraction"]
            first=cfg["transfer"]["first_checkpoint"]
            self.assertEqual(total,arm.START_FRAMES+budget*arm.FT.FRAMES_PER_UPDATE)
            self.assertLess(arm.START_FRAMES+1499*arm.FT.FRAMES_PER_UPDATE,(first+2)*stride)
            self.assertGreaterEqual(arm.START_FRAMES+1500*arm.FT.FRAMES_PER_UPDATE,(first+2)*stride)
            self.assertEqual(cfg["transfer"]["sampler"],"reward_and_continuation")

    def test_review_passes_absolute_cutoff_to_real_trainer_api(self):
        with TemporaryDirectory() as path, contextlib.redirect_stdout(io.StringIO()):
            args=SimpleNamespace(through=1500,budget=5000,eye="look",out=Path(path),describe=False)
            with patch.object(arm,"install"), patch.object(arm,"stage"), \
                    patch.object(arm.TR,"p1") as training, patch.object(arm,"verify_latest",return_value={}):
                arm.run(args)
            self.assertEqual(training.call_args.kwargs["updates"],9313)
            cfg=training.call_args.args[0]
            self.assertEqual(cfg["p1"]["frames"],17_922_048)
            self.assertEqual(training.call_args.kwargs["steps"],64)

    def test_finish_requires_review_monitor(self):
        with TemporaryDirectory() as path:
            args=SimpleNamespace(through=5000,budget=5000,eye="look",out=Path(path),describe=False)
            with self.assertRaisesRegex(ValueError,"1,500-update"):
                arm.run(args)

    def test_fallback_keeps_same_world_and_label_recipe(self):
        look,window=(arm.recipe(5000,eye) for eye in ("look","window"))
        for k in ("data","edm","record","caer","optimizer","losses"):
            self.assertEqual(look[k],window[k])

    def test_review_receipt_requires_monitor_and_accounts_for_eye_exposure(self):
        cfg=arm.recipe(5000,"look")
        n=1500*arm.FT.FRAMES_PER_UPDATE
        log=dict(chunk_frames=n,learned_fraction=.2)
        line=json.dumps(log)+"\n"
        fixture={k:{} for k in ("opt","carry","cache","record","streams","rng")}
        fixture.update(cfg=cfg,state={"update":9313,"frames":arm.START_FRAMES+n},
                       fixation_controller=dict(credit_targets=arm.GC.CREDIT_TARGETS,initialized=True,
                                                optimizer={"state":{"probe":1}},trace_rows=n,log_bytes=len(line),
                                                version=7,served_version=6,rung=1))
        with TemporaryDirectory() as directory:
            out=Path(directory)
            arm.TR.atomic_checkpoint(fixture,out/"latest.pt")
            (out/"ckpt_28.pt").hardlink_to(out/"latest.pt")
            (out/"log.jsonl").write_text("")
            with self.assertRaisesRegex(RuntimeError,"monitor"):
                arm.verify_latest(out,cfg,1500)
            (out/"log.jsonl").write_text(json.dumps(dict(update=9313,checkpoint=28,monitor={"g1":.1})))
            (out/"predictive_gaze.jsonl").write_text(line)
            with (out/"predictive_gaze.bin").open("wb") as f:
                f.truncate(n*arm.PE.TRACE.itemsize)
            result=arm.verify_latest(out,cfg,1500)
            self.assertEqual(result["frames_by_learned_mixture"],{"0.2":n})
            self.assertEqual(result["checkpoint"],28)


class DemoTest(unittest.TestCase):
    def test_demo_defaults_to_published_eye(self):
        viewer=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.viewer")
        with patch("sys.argv",["viewer","--proposal-mode","constrained"]),patch.object(viewer.PLAY,"main") as main:
            main.side_effect=lambda: self.assertIn("--published-eye",__import__("sys").argv)
            viewer.main()
            main.assert_called_once()

    def test_demo_rejects_uniform_share_override(self):
        viewer=importlib.import_module("artifacts.experiments.20261207_demo_rollout_stability.viewer")
        with patch("sys.argv",["viewer","--proposal-mode","constrained","--eye-share=0"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            viewer.main()


if __name__=="__main__":
    unittest.main()
