"""Repeat the matched trainer fork with independently ordered TRAIN streams and RNG.

DEV starts, targets, noise and the genuinely learned common acquisition tape stay
identical to the first fork. Both arms start with the same four-store weights and
the same warmed research eye. Run each action in a new process.
"""
import argparse
import sys
from . import trained_memory as experiment


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action", choices=("train","evaluate","report"))
    parser.add_argument("arm", nargs="?", choices=("native","fast"))
    args=parser.parse_args()
    sys.argv=sys.argv[:1]
    experiment.ROOT=experiment.ROOT/"seed2"
    experiment.SEED=80963
    if args.action=="train":
        experiment.train(args.arm)
    elif args.action=="evaluate":
        experiment.evaluate(args.arm,learned_gaze=True)
    else:
        experiment.report(learned_gaze=True)


if __name__=="__main__":
    main()
