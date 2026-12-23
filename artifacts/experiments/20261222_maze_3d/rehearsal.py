"""A dress rehearsal of the pilot on the mazes already there: the same run, stopped after the eye's first fit, with one early checkpoint. It asks
whether every part trains and is used (in_use.py, eye_test.py), not how good anything is; its weights are thrown away.
    PYTHONPATH=<this folder> python -P rehearsal.py FOLDER"""
import sys
from pathlib import Path

from saccade import train as TR

cfg = TR.load_cfg()
cfg["p1"]["checkpoint_every_fraction"] = 0.0381                          # 0.975 M frames: after 0.94 M, when the eye is first fitted
TR.p1(cfg, 1, Path(sys.argv[1]), updates=955)
