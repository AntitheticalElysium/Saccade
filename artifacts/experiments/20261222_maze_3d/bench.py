"""What AP1 costs on the mazes: the arm's own trainer on real chunks, at both chunk lengths, with the eye taught and served and
the store full, as in most of a run. Prints seconds per update.
    PYTHONPATH=<this folder> python -P bench.py STEPS UPDATES"""
import json, sys, tempfile
from pathlib import Path

from saccade import data as D, predictive_eye as E, train as TR

steps, updates = int(sys.argv[1]), int(sys.argv[2])
cfg, split = TR.load_cfg(), D.load_split(TR.load_cfg())
split["train"] = split["train"] or split["dev"]                          # before any training batch exists
D.load_split = lambda c: split
eye = cfg["fixation"]["predictive_eye"]
eye.update(label_after_frames=0, bootstrap_sites=32, bootstrap_steps=20, bootstrap_alternatives=4)
learn = E.Controller.learn


def serve(self, frames):                                                 # served as soon as it has been fitted once
    learn(self, frames)
    if self.initialized and not self.served_version:
        self.published.load_state_dict(self.candidate.state_dict())
        self.served_version = self.version
        self.mixture.fill_(self.settings["learned_share"])


E.Controller.learn = serve
with tempfile.TemporaryDirectory() as d:                                 # (/tmp is memory: nothing may stay there)
    TR.p1(cfg, 1, Path(d), updates=updates, steps=steps, checkpoints=False, log_every=max(1, updates // 6))
