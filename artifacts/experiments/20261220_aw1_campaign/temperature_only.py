"""Matched gaze temperature at training and use. No C2 loss or score."""

from adapt import Active, Continuation, run
from net import torch, setup, DEV, RUN, np
from agent import Selector
import evaluate as E
from analysis import gather, judge, trajectories, factual
import sys


def warm(self, logits, first, mixture=0.8, motor_weight=0.25):
    assert self.tag == "00" and not self.b3 and not self.c2
    x = logits[:, :, :2].sum(-1)
    x = x / (1 + self.share * motor_weight)
    prob = (x / 0.125).softmax(-1)
    return torch.where(first[:, None], torch.full_like(prob, 1 / 49), prob * mixture + (1 - mixture) / 49)


def train():
    setup()
    a = Continuation("warm_00", ["revise"], base=RUN / "motors/latest.pt")
    a.eye = Active(a, "00", True)
    if a.step == 0:
        a.eye.head.share.zero_()
    else:
        assert float(a.eye.head.share) == min(1.0, a.step / 32)
    run(a, 256, 64, 4, 25)


def report():
    for mode in ("samples", "games"):
        z = {}
        ids = None
        for key in ("live_00", "warm_00", "ramp_01"):
            v = gather(mode + "_" + key + ("_revise" if mode == "games" else ""))
            if ids is None:
                ids = v["rows"]
            assert np.array_equal(ids, v["rows"])
            z[key] = trajectories(v) if mode == "games" else factual(v, "revise")
        judge(
            z, [("ramp_01", "warm_00"), ("warm_00", "live_00"), ("ramp_01", "live_00")], "temp_" + mode, ids
        )


if __name__ == "__main__":
    Selector.dist = warm
    if sys.argv[1] == "train":
        train()
    elif sys.argv[1] == "test":
        E.main(["warm_00"])
    else:
        report()
