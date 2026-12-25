"""The report on made-up measurements: each trap Codex's audit set (20261223_writer_review, report_test.py) must change an answer or stop the report.
    python test_read.py        # CPU, from the repository root"""
import contextlib, io, json, os, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.getcwd())
import read
from saccade.predictive_eye import TRACE

rng = np.random.default_rng(0)
reward = rng.choice([0., 0.1, -0.2, 1.], (144, 2520), p=[.9, .05, .03, .02])
life = (np.arange(2520) // 700)[None].repeat(144, 0)
base = rng.gamma(1., 0.1, (144, 2520))


def report(change):
    z = {}
    for k, gain in (("start", 0.), ("near", 0.002), ("far", 0.004)):
        on = base - gain * rng.uniform(0.5, 1.5, base.shape)
        z[k] = {"persistent reward": reward.copy(), "persistent life": life, "persistent reward, on": on, "persistent reward, off": base + 0.002 + gain / 10, "persistent reward, this life only": base + 0.001, "persistent reward, another world's": base + gain / 10,
                "persistent continuation, on": np.full_like(base, 0.01), "ordinary": np.tile([5., 1., 300.], (397, 1)), "g1": np.array([.0015, .0017]), "run": np.array(k)}
    change(z)
    with tempfile.TemporaryDirectory() as t:
        read.OUT = read.HERE = Path(t)
        for k, v in z.items():
            np.savez(read.OUT / f"read-{k}.npz", **v)
            (read.OUT / k).mkdir()
            (read.OUT / k / "run.json").write_text(json.dumps({"id": k}))
            np.zeros(100, TRACE).tofile(read.OUT / k / "predictive_gaze.bin")
        text = io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                read.report()
        except AssertionError as e:
            return [f"stopped: {e}"]
    return text.getvalue().splitlines()[-3:]


def far(z, **k):
    for n, v in k.items():
        z["far"][n.replace("__", ", ").replace("_", " ")] = v


YES = ["1. does far credit beat near? yes | cost over 1%: none", "2. is the agent better than AP1.5? yes | cost over 1%: none", "3. through its memory? its own past beats another world's: yes | more than near's: yes"]
CASES = {"far truly better": (lambda z: None, YES),
         "both arms' pictures 6% worse": (lambda z: [z[k].update(g1=z[k]["g1"] * 1.06) for k in ("near", "far")], [YES[0], "2. is the agent better than AP1.5? yes | cost over 1%: picture, ordinary +6.0%, picture, persistent +6.0%", YES[2]]),
         "other rewards in one arm": (lambda z: z["far"]["persistent reward"].__setitem__((0, 0), 9.), ["stopped: far: other worlds or games"]),
         "a guard is not a number": (lambda z: z["far"]["g1"].__setitem__(0, np.nan), ["stopped: far: a measurement is not finite"]),
         "far better with another world's memory": (lambda z: z["far"].update({"persistent reward, another world's": z["far"]["persistent reward, on"] - 0.001}), [*YES[:2], "3. through its memory? its own past beats another world's: no, worse | more than near's: no, worse"]),
         "endings twice as bad": (lambda z: z["far"].update({"persistent continuation, on": np.full_like(base, 0.02)}), [q.replace("none", "ending, persistent +100.0%") if i < 2 else q for i, q in enumerate(YES)]),
         "another run's checkpoint": (lambda z: z["far"].update(run=np.array("old")), ["stopped: far: not this run's checkpoint"]),
         "no difference": (lambda z: z["far"].update({k: v for k, v in z["near"].items() if k != "run"}), None)}
for name, (change, want) in CASES.items():
    got = report(change)
    assert got == want if want else got[0].startswith("1. does far credit beat near? unresolved"), (name, got)
    print("right:", name)
