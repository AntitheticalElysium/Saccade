"""Exercise the staged release decision with one deliberately invalid result at a time.
This never trains a head and never writes to the rehearsal."""

from pathlib import Path
import tempfile, contextlib, json, io, copy
from types import SimpleNamespace
from unittest.mock import patch
import arm
from arm import PE, torch

HERE = Path(__file__).resolve().parent


def test():
    first, late = json.loads((HERE / "full_panel.json").read_text())["decisions"]
    trials = {}

    def damage(band):
        band.update(mean=-1.0, lower=-1.01, upper=-0.99)

    with tempfile.TemporaryDirectory(dir=HERE / "run") as d:
        for which in ("missing", "inconclusive", "harm", "challenger", "incumbent"):
            old = which in ("challenger", "incumbent")
            stats = copy.deepcopy((late if old else first)["readings"])
            if which == "missing":
                stats["candidate"]["changed_reward"] = None
            if which == "inconclusive":
                stats["candidate"]["visual"]["lower"] = -2.0
            if which == "harm":
                damage(stats["candidate"]["visual"])
            if which == "challenger":
                damage(stats["versus"]["reward"])
            if which == "incumbent":
                damage(stats["served"]["reward"])
                damage(stats["candidate"]["reward"])
            eye = SimpleNamespace(
                settings=arm.recipe()["fixation"]["predictive_eye"],
                initialized=True,
                version=7,
                served_version=3 if old else 0,
                mixture=torch.tensor(0.8 if old else 0.0),
                log=Path(d) / "eye.jsonl",
            )
            with patch.object(PE, "qualify", lambda *a: stats), contextlib.redirect_stdout(io.StringIO()):
                assert not PE.Controller.release(eye, None, [], 10)
            log = json.loads(eye.log.read_text().splitlines()[-1])
            assert (eye.served_version == 3) == (which == "challenger")
            assert bool(eye.mixture) == (which == "challenger")
            trials[which] = {
                "version": eye.served_version,
                "rate": round(eye.mixture.item(), 3),
                "result": log["status"],
            }
    print(trials)
    (HERE / "refusal.json").write_text(json.dumps(trials, indent=1) + "\n")


if __name__ == "__main__":
    test()
