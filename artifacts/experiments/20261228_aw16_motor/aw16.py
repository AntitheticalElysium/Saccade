"""What AW1.6 stands on: AP1.6's world and its speed-ups (20261227_ap16_mazes/fast.py), the motor made for it (build.py) and the settings (aw16.yaml). Every program here begins by importing it."""
import hashlib, importlib.util, json, os, sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "20261227_ap16_mazes"))
from fast import D, M, ROOT, TR, chosen, configuration, mark, np, pin, torch      # (first of all: it chooses the package)
from saccade import gaze_rollout as GR, space as SP

SET = yaml.safe_load((HERE / "aw16.yaml").read_text())
PARENT, BASE = ROOT / "artifacts/saccade_ap16_maze/p1_world1/latest.pt", ROOT / "artifacts/saccade_aw16_maze/world1"
OWN, OUT = Path.home() / ".cache/saccade_runs/20261228_aw16_motor/own", HERE       # its own games, round by round (0.25 GB each); what the exam and the score write
if os.environ.get("AW16_REHEARSE"):                                      # the whole run in small, in a folder of its own (launch.sh rehearse)
    SET, OUT = {k: {**v, **SET["rehearsal"].get(k, {})} for k, v in SET.items()}, HERE / "run/rehearsal"
    BASE, OWN = OUT / "world1", OUT / "own"


def load(name):
    """A module of arm/, the very one that was built."""
    path = HERE / f"arm/{name}.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == json.loads((HERE / "package.json").read_text())[path.name], f"{path} is not the file that was built"
    spec = importlib.util.spec_from_file_location(f"aw16_{name}", path)
    sys.modules[spec.name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MO = load("motor")


def settings():
    """AP1.6's configuration, its sleeping motor block replaced by AW1.6's."""
    return {**mark(configuration()), "motor": SET["motor"]}
