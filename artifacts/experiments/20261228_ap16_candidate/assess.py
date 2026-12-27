"""Read-only, source-identified place measurement on one owner's checkpoint or the cold fixture."""

from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
import sys, time, json, hashlib
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import entry
from entry import arm, causal
from runtime import variants, check
from expected import judge as J, S
import scale, support, one_view, during, crossed, cross


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n")
    tmp.replace(path)


def select(name):
    if name == "fixture":
        ck = HERE / "run/direct/pieces/ckpt_02.pt"
        cfg = arm.rehearse(True)
        frames = 32768
    else:
        if name not in [f"{x:02d}" for x in range(1, 11)]:
            raise ValueError("Use a numbered owner checkpoint")
        ck = entry.OUT / ("ckpt_" + name + ".pt")
        cfg = arm.recipe()
        frames = int(name) * entry.WIDTH
    data = torch.load(ck, weights_only=False, mmap=True, map_location="cpu")
    arm.TR.validate_resume(data, cfg, 1, entry.identity(cfg))
    if data["state"]["frames"] != frames or any(k.startswith("motor.") for k in data["model"]):
        raise ValueError("Wrong exposure or policy")
    meta = dict(
        name=name,
        frames=frames,
        file=str(ck.relative_to(arm.ROOT)),
        teacher="simulation-relative",
        checkpoint=sha(ck),
        eye=data["fixation_controller"]["served_version"],
        source=entry.proposal()["identity"],
    )
    root = HERE / "run" / ("assess-" + name + "-" + meta["checkpoint"][:16])
    root.mkdir(parents=True, exist_ok=True)
    identity = root / "identity.json"
    if identity.exists():
        assert json.loads(identity.read_text()) == meta
    else:
        write(identity, meta)
    return root, ck, meta


def fit(root, ck):
    check()
    tic = time.monotonic()
    with (
        scale.use("off"),
        patch.object(scale, "SOURCE", ck),
        patch.object(scale, "TRAIN", root / "training.npz"),
        patch.object(scale, "CAL", root / "calibration.json"),
        patch.object(S, "instrument", causal.instrument),
    ):
        if not scale.TRAIN.exists():
            variants.replacement(scale.prepare, [("[1024:1120]", "[400:496]")])()
        scale.fit()
        assert json.loads(scale.CAL.read_text())["blocks"] == 1440
    timing = time.monotonic() - tic
    write(root / "seconds.json", dict(time=timing))
    print("training-only calibration", timing)


def signed(root, ck, record):
    def verify():
        return torch.load(ck, weights_only=False, mmap=True, map_location="cpu"), dict(
            ancestor=record["checkpoint"]
        )

    class state:
        pass

    state.verify = verify
    state.CAL = root / "calibration.json"
    state.LAB = root
    target = root / "signed.json"
    with patch.object(S, "instrument", causal.instrument):
        variants.replacement(
            during.estimate, [('"pre_896.npz"', '"training.npz"')], after=state, CAL=target
        )()
    assert json.loads(target.read_text())["learner"] == record["checkpoint"]


def replay(root, ck, meta, group):
    assert group in ("first", "second")
    lens = json.loads((root / "signed.json").read_text())
    assert lens["learner"] == meta["checkpoint"]

    class Alias:
        def __truediv__(self, file):
            if file == group + ".pt":
                return ck
            if not file.startswith(group + "-") or not file.endswith(".npz"):
                raise ValueError(file)
            return root / file

    with (
        cross.extra() if group == "second" else nullcontext(),
        patch.object(J, "ROOT", Alias()),
        patch.object(one_view, "solution", lambda: lens["line"]),
        patch.object(scale, "CAL", root / "calibration.json"),
        support.use(),
    ):
        J.run(group, ["count", "clean_count"])
        with one_view.use():
            J.run(group, ["intact", "clean", "wrong"])
            with patch.object(S, "prepare", crossed.borrow(S.prepare)):
                J.run(group, ["foreign"])


def report(root, meta, group):
    assert group in ("first", "second")
    with cross.extra() if group == "second" else nullcontext():
        changes = [('("intact", "wrong"),', '("intact", "wrong"),\n        ("intact","foreign"),')]
        if group == "second":
            changes.extend([("np.arange(12)", "np.arange(36)"), ("np.arange(12, 24)", "np.arange(36, 72)")])
        grade = variants.replacement(J.report, changes, TESTS=[*J.TESTS, "foreign"], ROOT=root, HOME=root)
        grade(group)
        result = json.loads((root / (group + "_scores.json")).read_text())
        assert result["eligible"] == (2455 if group == "first" else 7489)
        result["lineage"] = meta
        result["audit"] = {k: sha(root / k) for k in ("calibration.json", "signed.json", "training.npz")}
        result["seconds"] = json.loads((root / "seconds.json").read_text())
        write(
            HERE / ("assessed_" + group + ".json")
            if meta["name"] == "fixture"
            else root / (group + "_report.json"),
            result,
        )


if __name__ == "__main__":
    operation, name = sys.argv[1:3]
    root, ck, meta = select(name)
    print(meta, flush=True)
    if operation == "fit":
        fit(root, ck)
    elif operation == "signed":
        signed(root, ck, meta)
    elif operation == "replay":
        replay(root, ck, meta, sys.argv[3])
    elif operation == "report":
        report(root, meta, sys.argv[3])
    elif operation != "verify":
        raise ValueError(operation)
    assert sha(ck) == meta["checkpoint"]
