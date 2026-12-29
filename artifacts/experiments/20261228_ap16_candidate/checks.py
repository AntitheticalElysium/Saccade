"""Driver and monitor tests. No device work, file approval or run."""

import tempfile, json, copy, subprocess
from pathlib import Path
import entry as e


def rejects(fn, spec=ValueError):
    try:
        fn()
    except spec:
        return
    raise AssertionError("invalid input passed")


def main():
    expected = e.proposal()
    env = dict(MAMBA_DETERMINISTIC="1", QS_NO_RELOAD_POPUP="1")
    e.protect(env)
    rejects(lambda: e.protect({}))
    for k in ("QS_WINDOWS", "QS_PANEL", "QS_ORDER", "QS_THREADS", "QS_UNKNOWN"):
        rejects(lambda: e.protect({**env, k: "1024"}))
    assert not expected["ready"]
    rejects(lambda: e.validate(expected, expected))
    approved = dict(expected, ready=True)
    assert e.validate(approved, expected) == 0
    for field, value in [
        ("arm", "foreign"),
        ("identity", "other"),
        ("mode", "base"),
        ("reviewed_through", 11),
        ("ready", 1),
    ]:
        rejects(lambda: e.validate(dict(approved, **{field: value}), expected))
    references = json.loads(e.REFERENCE.read_text())
    source = e.arm.ROOT / references["source"]
    assert e.TR.file_sha256(source) == references["sha256"]
    logs = [json.loads(line) for line in source.read_text().splitlines()]
    assert e.monitor_readings(logs, 0) is None
    # The stored reference and the historical journal give exactly one ratio per measurement.
    rows = [row for row in logs if "monitor" in row]
    assert len(rows) == 10
    for j, row in enumerate(rows):
        assert row["monitor"]["g1"] == references["readings"][j]["g1"]
    mod = copy.deepcopy(rows)
    for i in (0, 2, 3, 7, 8):
        mod[i]["monitor"]["g1"] *= 1.151
    assert e.monitor_readings(mod[:3], 0) is None
    assert e.monitor_readings(mod, 0) == 4
    assert e.monitor_readings(mod, 4) == 9
    assert e.monitor_readings(mod, 9) is None
    rejects(lambda: e.monitor_readings(mod[1:], 0))
    rejects(lambda: e.monitor_readings(mod[:3], 4))
    rejects(lambda: e.monitor_readings(rows + [rows[-1]], 0))
    bad = copy.deepcopy(rows)
    bad[1]["monitor"]["g1"] = float("nan")
    rejects(lambda: e.monitor_readings(bad, 0))
    with tempfile.TemporaryDirectory() as p:
        path = Path(p) / "log.jsonl"
        first = b'{"update":1}\n'
        following = b'{"update":2}\n'
        for raw, valid in [
            (first, first),
            (first + following[:-1], first + following),
            (first + following[:-2], first),
            (first + b'{"update":', first),
        ]:
            path.write_bytes(raw)
            e.restore_trace(path)
            assert path.read_bytes() == valid
        path.write_bytes(b'{"bad"\n{"bad"')
        rejects(lambda: e.restore_trace(path))
        path.write_text("".join(json.dumps(row) + "\n" for row in mod))
        engine = e.Watched(Path(p), 0)
        rejects(engine.read, e.Review)
        # Only execute a copy in a private directory with no configuration or launch files.
        wrapper = Path(p) / "launch.sh"
        wrapper.write_bytes((e.HERE / "launch.sh").read_bytes())
        # No inherited environment or GPU is reached.
        a = subprocess.run(["bash", str(wrapper)], text=True, stdout=subprocess.PIPE)
        assert a.returncode == 2 and "no launch decision" in a.stdout
    print("driver checks passed", expected["identity"])


if __name__ == "__main__":
    main()
