import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from .scheduled_continue import ScheduledController, arm, desired_rung, initial_policy, schedule, stage, verified_review_receipt


def frame(update):
    return arm.START_FRAMES + update * arm.FT.FRAMES_PER_UPDATE


class ScheduleTest(unittest.TestCase):
    def test_failed_1k_sets_delayed_schedule(self):
        self.assertEqual(schedule(False),[[1500,1],[2500,2],[3500,3],[4500,4]])
        self.assertEqual(desired_rung(schedule(False),2499,0),1)
        self.assertEqual(desired_rung(schedule(False),2500,0),2)

    def test_early_qualification_keeps_the_original_cadence(self):
        self.assertEqual(schedule(True),[[1500,1],[2000,2],[3000,3],[4000,4]])
        self.assertEqual(desired_rung(schedule(True),1500,2),2)

    def controller(self,path):
        e=ScheduledController.__new__(ScheduledController)
        e.cfg={"transfer":{"exposure_policy":{"stages":schedule(False),"initial_rung":1}}}
        e.settings={"release_after_frames":0}
        e.candidate=torch.nn.Linear(2,2)
        e.published=torch.nn.Linear(2,2)
        e.initialized=True
        e.version=90
        e.served_version=70
        e.rung=1
        e.mixture=torch.tensor(.2)
        e.last_validation_frame=-1
        e.trace=Path(path)/"predictive_gaze.bin"
        return e

    def test_failed_guard_at_scheduled_boundary_still_publishes(self):
        with TemporaryDirectory() as path:
            e=self.controller(path)
            ok=e.publish(version=e.version,frames=frame(2500),common={"visual_lower":0.,"rare_reward_lower":0.},
                         outcomes={"terminal_dev":{"lower":-.02}},fraction=.4)
            self.assertTrue(ok)
            self.assertEqual(e.rung,2)
            torch.testing.assert_close(e.mixture,torch.tensor(.4))
            self.assertEqual(e.served_version,e.version)

    def test_pass_between_boundaries_leaves_served_weights_exact(self):
        with TemporaryDirectory() as path:
            e=self.controller(path)
            before={k:v.clone() for k,v in e.published.state_dict().items()}
            ok=e.publish(version=e.version,frames=frame(2000),common={"visual_lower":0.,"rare_reward_lower":0.},
                         outcomes={"terminal_dev":{"lower":0.}},fraction=.4)
            self.assertFalse(ok)
            self.assertEqual(e.rung,1)
            self.assertEqual(e.served_version,70)
            for k,v in e.published.state_dict().items():
                torch.testing.assert_close(v,before[k],atol=0.,rtol=0.)

    def test_handoff_preserves_training_state_and_publishes_the_fitted_head(self):
        with TemporaryDirectory() as path:
            source_dir = Path(path) / "review"
            source_dir.mkdir()
            trace = b"saved gaze trace"
            (source_dir / "predictive_gaze.bin").write_bytes(trace)
            grade = {"accepted": True, "fraction_tested": .2, "frames": frame(1500)}
            (source_dir / "eye_qualification.jsonl").write_text(json.dumps(grade) + "\n")
            source = {"state": {"frames": frame(1500)}, "opt": torch.ones(2),
                      "fixation_controller": {"rung": 0, "version": 90, "served_version": 0,
                                              "candidate": {"head": torch.ones(2)},
                                              "published": {"head": torch.zeros(2)}}}
            policy = initial_policy(source_dir, source["fixation_controller"])
            self.assertFalse(policy["passed_by_1000"])
            out = Path(path) / "scheduled"
            stage(source, source_dir, {"transfer": {"exposure_policy": policy}}, out, {"checkpoint": 28}, {})
            ckpt = torch.load(out / "latest.pt", weights_only=True)
            eye = ckpt["fixation_controller"]
            self.assertEqual((eye["rung"], eye["served_version"]), (1, 90))
            torch.testing.assert_close(eye["published"]["head"], eye["candidate"]["head"])
            torch.testing.assert_close(ckpt["opt"], source["opt"])
            self.assertEqual(ckpt["state"], source["state"])
            self.assertEqual((out / "predictive_gaze.bin").read_bytes(), trace)
            self.assertEqual(source["fixation_controller"]["rung"], 0)

    def test_receipt_compares_json_values_and_checks_digest(self):
        with TemporaryDirectory() as path:
            source = Path(path)
            receipt = source / "through_1500.json"
            actual = {"credit_targets": ("joint_outcome", "future_visual"), "latest_sha256": "original"}
            receipt.write_text(json.dumps(actual))
            with patch.object(arm, "verify_latest", return_value=actual):
                self.assertEqual(verified_review_receipt(source, {})["latest_sha256"], "original")
                receipt.write_text(json.dumps(dict(actual, latest_sha256="changed")))
                with self.assertRaisesRegex(RuntimeError, "does not match"):
                    verified_review_receipt(source, {})


if __name__=="__main__":
    unittest.main()
