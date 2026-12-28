"""Generate an unapplied patch for Claude. Exercise good and bad round restarts on private CPU fixtures."""

from pathlib import Path
import json, tempfile, sys, subprocess, os, difflib
import torch
import round_guard as G
from boundary import early_lock

HOME = Path(__file__).parent.resolve()
BASE = HOME.parents[2]
A = HOME.parent / "20261228_aw16_motor"


def proposed():
    files = {}
    name = "launch.sh"
    initial = (A / name).read_text()
    s = early_lock(initial)
    line = 'for k in $(seq "$rounds"); do'
    assert s.count(line) == 1
    files[name] = s.replace(
        line, "CUDA_VISIBLE_DEVICES= ../../../.venv/bin/python -B round_guard.py\n" + line
    )
    files["round_guard.py"] = (HOME / "round_guard.py").read_text()
    name = "play.py"
    s = (A / name).read_text()

    def replace(s, left, right):
        assert s.count(left) == 1, (left, s.count(left))
        return s.replace(left, right)

    s = replace(s, "def own_round(k):", "def own_round(k, source=None):")
    part = next(x for x in s.splitlines() if "manifest.json" in x and "write_text" in x)
    s = replace(s, part, "    from round_guard import save_manifest\n    save_manifest(folder, source)")
    s = replace(
        s,
        '    own_round(int(sys.argv[2])) if sys.argv[1] == "round" else official()',
        """    if sys.argv[1] == "round":
        from round_guard import verify
        k = int(sys.argv[2])
        source = verify(BASE / "latest.pt", OWN, SET["own_games"], k)
        if source is not None:
            own_round(k, source)
    else:
        official()""",
    )
    files[name] = s
    name = "train.py"
    s = (A / name).read_text()
    s = replace(s, '"play.py", "arm/motor.py"', '"play.py", "round_guard.py", "arm/motor.py"')
    files[name] = s
    return files


def generate():
    docs = proposed()
    patch = []
    for key, body in docs.items():
        filename = A / key
        path = str(filename.relative_to(BASE))
        if key.endswith(".py"):
            compile(body, str(filename), "exec")
        original = filename.read_text() if filename.exists() else ""
        patch.append(f"diff --git a/{path} b/{path}\n")
        if not original:
            patch.append("new file mode 100644\n")
        patch.extend(
            difflib.unified_diff(
                original.splitlines(True),
                body.splitlines(True),
                "a/" + path if original else "/dev/null",
                "b/" + path,
                n=2,
            )
        )
    dst = HOME / "runner.patch"
    dst.write_text("".join(x.rstrip() + chr(10) if x.isspace() else x for x in patch))
    subprocess.run(["git", "apply", "--check", str(dst)], cwd=BASE, check=True)
    return docs


def check(path):
    settings = dict(every=200, rounds=14)
    latest, folder = path / "latest.pt", path / "own"
    folder.mkdir()

    def rnd(k):
        return folder / f"round-{k:02d}"

    def save(at, n, run="trial", mark=0):
        ck = dict(
            state=dict(update=1000 + at, began=1000),
            provenance={"training": run},
            streams={"rounds": [str(rnd(i + 1)) for i in range(n)]},
            mark=mark,
        )
        torch.save(ck, latest)

    tests = {}

    def require(name, fn, ok):
        try:
            val = fn()
        except (RuntimeError, KeyError, FileNotFoundError, json.JSONDecodeError) as err:
            if ok:
                raise
            tests[name] = str(err).split("/")[-1]
            return
        assert ok, name
        tests[name] = True
        return val

    def run(k=None):
        return G.verify(latest, folder, settings, k)

    require("fresh launch", run, True)
    save(200, 0)
    require("before first play", run, True)
    src = require("play 1", lambda: run(1), True)
    assert src["round"] == 1
    f = rnd(1)
    f.mkdir()
    (f / "games.pt").write_bytes(b"made here")
    require("interrupted play can be re-run immediately", lambda: run(1), True)
    (f / "facts.pt").write_bytes(b"labelled here")
    G.save_manifest(f, src)
    require("whole round can be reused", run, True)
    assert require("no second play", lambda: run(1), True) is None
    save(200, 0, mark=1)
    require("wrong checkpoint at same stage", run, False)
    save(375, 1)
    require("inside next stage", run, True)
    require("playing ahead", lambda: run(2), False)
    save(400, 1)
    require("next round due", run, True)
    save(400, 1, "other")
    require("another run", run, False)
    save(400, 1)
    (f / "facts.pt").write_bytes(b"new")
    require("label corruption", run, False)
    (f / "facts.pt").write_bytes(b"labelled here")
    (f / "games.pt").rename(f / "missing")
    require("game missing", run, False)
    (f / "missing").rename(f / "games.pt")
    (f / "manifest.json").rename(f / "absent")
    require("old round unavailable", run, False)
    (f / "absent").rename(f / "manifest.json")
    rnd(8).mkdir()
    require("future round", run, False)
    return tests


if __name__ == "__main__":
    docs = generate()
    with tempfile.TemporaryDirectory(dir=HOME / "run") as w:
        root = Path(w)
        (root / "launch.sh").write_text(docs["launch.sh"])
        subprocess.run(["bash", "-n", str(root / "launch.sh")], check=True)
        checked = check(root)
    print(len(checked), flush=True)
    (HOME / "seal_tests.json").write_text(json.dumps(checked, indent=1) + "\n")
