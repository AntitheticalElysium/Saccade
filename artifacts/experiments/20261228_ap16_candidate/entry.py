"""Owner entry for the real AP1.6 schedule. Default to a read-only check.
A launch requires the staging convention, a fresh identity and a clear device.
There is no code here which creates an approval or schedules training.
"""

from pathlib import Path
from unittest.mock import patch
import fcntl, hashlib, json, math, os, shutil, sys, tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arm
import maze_instrument_schedule as causal
from arm import TR, torch

DECISION = HERE / "decision.json"
OUT = HERE / "run/world1"
SOURCE = arm.identity
REFERENCE = HERE / "prior.json"
WIDTH = 2560000
FREE = 4 * 2**30


def identity(cfg):
    base = SOURCE(cfg)
    for path in [
        Path(__file__).resolve(),
        HERE / "launch.sh",
        HERE / "maze_instrument_schedule.py",
        REFERENCE,
        arm.V.parent / "20261226_query_speed/run.sh",
        arm.V.parent / "20261228_sensed_place/transfer.py",
    ]:
        base["source_sha256"][str(path.relative_to(arm.ROOT))] = TR.file_sha256(path)
    return base


def proposal():
    cfg = arm.recipe()
    arm.validate(cfg)
    if cfg["p1"]["frames"] != 10 * WIDTH or "watcher" in vars(TR):
        raise ValueError("Expected the unmodified AP1 schedule without a policy")
    if not math.isclose(cfg["p1"]["checkpoint_every_fraction"], 0.1):
        raise ValueError("Unexpected checkpoint interval")
    meta = identity(cfg)
    design = dict(
        configuration=cfg, version=1, **{k: meta[k] for k in ("manifest_sha256", "source_sha256", "torch")}
    )
    digest = hashlib.sha256(json.dumps(design, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(arm=HERE.name, mode=arm.FAST, identity=digest, ready=False, reviewed_through=0)


def validate(d, expected):
    if d.get("ready") is not True or any(d.get(k) != expected[k] for k in ("identity", "mode", "arm")):
        raise ValueError("Missing review or different run, source, recipe or corpus")
    n = d.get("reviewed_through", 0)
    if type(n) != int or not 0 <= n <= 10:
        raise ValueError("Invalid review index")
    return n


def references():
    levels = json.loads(REFERENCE.read_text())["readings"]
    if len(levels) != 10:
        raise ValueError("Missing prior levels")
    for i, d in enumerate(levels, 1):
        if (i, i * WIDTH, 2000) != (d["index"], d["frames"], d["windows"]) or not d["g1"] > 0:
            raise ValueError("Invalid baseline")
    return levels


def monitor_readings(lines, reviewed):
    """Honor the staging rule. A missing result is never a passing result."""
    levels = references()
    table = {}
    for row in lines:
        if "monitor" not in row:
            continue
        j = row["checkpoint"]
        if type(j) != int or j in table or not 1 <= j <= len(levels):
            raise ValueError("Unknown checkpoint")
        mon = row["monitor"]
        if (row["frames"], mon["windows"]) != (j * WIDTH, 2000) or not math.isfinite(mon["g1"]):
            raise ValueError("Bad monitor record")
        table[j] = mon["g1"] / levels[j - 1]["g1"]
    if sorted(table) != list(range(1, len(table) + 1)):
        raise ValueError("A check is missing")
    if reviewed > len(table):
        raise ValueError("Cannot mark unseen results as reviewed")
    return next(
        (i for i in range(max(2, reviewed + 1), len(table) + 1) if min(table[i], table[i - 1]) > 1.15), None
    )


class Review(Exception):
    pass


class Watched(causal.Engine):
    def __init__(self, root, reviewed):
        super().__init__()
        self.root = root
        self.ack = reviewed
        self.inspect = True

    def monitor(self, *a, **kw):
        value = super().monitor(*a, **kw)
        self.inspect = True
        return value

    def read(self):
        # The original trainer has atomically written latest and flushed
        # this log, including any missing monitor it had to backfill.
        if self.inspect:
            rows = map(json.loads, (self.root / "log.jsonl").read_text().splitlines())
            i = monitor_readings(rows, self.ack)
            if i:
                raise Review(i)
            self.inspect = False

    def acquire(self, *a, **kw):
        self.read()
        return super().acquire(*a, **kw)


def restore_trace(path):
    """Only if the last line is incomplete and a separately validated latest exists.
    A bad earlier line is a hard error. The old file is replaced atomically.
    """
    if not path.is_file():
        return
    raw = path.read_bytes()
    if not raw or raw.endswith(b"\n"):
        return
    head, _, last = raw.rpartition(b"\n")
    for entry in head.splitlines():
        json.loads(entry)
    try:
        json.loads(last)
        repaired = raw + b"\n"
    except (ValueError, UnicodeError):
        repaired = (head + b"\n") if head else b""
    partial = path.with_name("trace.recovery")
    with partial.open("wb") as out:
        out.write(repaired)
        out.flush()
        os.fsync(out.fileno())
    os.replace(partial, path)


def protect(env):
    # Quickshell UI option inherited from this desktop. It is never read by a kernel.
    altered = sorted(k for k in env if k.startswith("QS_") and k != "QS_NO_RELOAD_POPUP")
    if env.get("MAMBA_DETERMINISTIC") != "1" or altered:
        raise ValueError(f"Wrong derivative configuration or kernel overrides {altered}")


def execute(cfg, root, reviewed, limit=None):
    if torch.cuda.get_device_capability() != (8, 6):
        raise ValueError("Revalidate timing and kernels on this card")
    if torch.cuda.device_count() != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("Expected the staging device guard")
    protect(os.environ)
    if shutil.disk_usage(HERE).free <= FREE:
        raise OSError("Insufficient disk space for a checkpoint")
    if root.exists() and root.is_symlink():
        raise ValueError("Unexpected destination")
    latest = root / "latest.pt"
    engine = Watched(root, reviewed)
    with patch.object(arm, "identity", identity):
        if latest.is_file():
            arm.inspect_state(cfg, latest)
            restore_trace(root / "log.jsonl")
        elif reviewed or (root.exists() and any(root.iterdir())):
            raise ValueError("Nonempty directory without a recovery checkpoint or stale review")
        torch.cuda.set_per_process_memory_fraction(0.868)
        try:
            learner = arm.bind(engine)
            learner(cfg, 1, root, updates=limit, checkpoints=True, log_every=25)
            engine.read()
        except Review as e:
            print("Saved and stopped for comparison after checkpoint", e.args[0], flush=True)
            return "review"
        finally:
            engine.close()
    return "complete" if limit is None else "canary"


def production():
    if not DECISION.is_file():
        raise FileNotFoundError("No launch decision")
    if not __debug__:
        raise RuntimeError("Safety checks are required")
    # This descriptor is inherited from the existing startup wrapper.
    if os.name != "posix" or not os.path.samefile(8, HERE / "run/lock"):
        raise RuntimeError("Launch through the owner wrapper")
    fcntl.flock(8, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = json.loads(DECISION.read_text())
    target = proposal()
    ack = validate(spec, target)
    print("AP1.6", target["identity"], str(OUT), flush=True)
    print(execute(arm.recipe(), OUT, ack), flush=True)


def canary():
    from runtime import check

    check()
    assert OUT.resolve().parent == HERE / "run"
    before = OUT.exists()
    with tempfile.TemporaryDirectory(dir=HERE / "run") as folder:
        cfg = arm.recipe()
        key = proposal()["identity"]
        d = Path(folder)
        result = execute(cfg, d, 0, limit=2)
        assert result == "canary" and OUT.exists() == before
        with patch.object(arm, "identity", identity):
            saved = arm.inspect_state(cfg, d / "latest.pt")
        rows = [json.loads(s) for s in (d / "log.jsonl").read_text().splitlines()]
        assert saved["state"]["frames"] == 0 and len(rows) == 1 and rows[0]["frames"] == 1024
        assert rows[0]["retained_projections"] == [0, 0]
        assert (d / "predictive_gaze.bin").stat().st_size == 2048 * 17
        census = dict(digest=key, updates=2, initial=saved["state"], first_logged=rows[0], observations=2048)
        (HERE / "standard_start.json").write_text(json.dumps(census, indent=1, allow_nan=False) + "\n")
        print(result, census["observations"])


if __name__ == "__main__":
    cmd = sys.argv[1:] or ["show"]
    if cmd == ["show"]:
        print(json.dumps(proposal(), indent=2))
    elif cmd == ["canary"]:
        canary()
    elif cmd == ["train"]:
        production()
    else:
        raise ValueError("Unknown task")
