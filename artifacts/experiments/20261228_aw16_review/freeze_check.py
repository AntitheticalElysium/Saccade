"""Verify a proposed guard for the frozen-memory ablation only.
Every change, including the test extension, is local to a temporary copy from git.
"""

from pathlib import Path
import sys, tempfile, os, subprocess, difflib, json, hashlib

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
SOURCE = HERE.parent / "20261228_maze_dreams"
PIN = "21a37731"


def read(k):
    return subprocess.check_output(
        ["git", "show", PIN + ":" + str((SOURCE / k).relative_to(BASE))], cwd=BASE
    ).decode()


def modifications():
    old = read("dream.py")
    marker = "        if t:\n            den.place.settle("
    assert old.count(marker) == 1
    edited = old.replace(
        marker,
        '        # Under this intervention the last real row cannot acquire a dreamed outcome.\n        if t and not ("memory" in self.lived and st.t == self.closed):\n            den.place.settle(',
    )
    orig = read("test_dream.py")
    tag = "def test_what_is_dreamt_can_be_doubted("
    assert orig.count(tag) == 1
    job = '''def test_frozen_boundary_after_the_window(world, two):
    """The first dreamed outcome would settle the last real row. Test it after that row becomes readable."""
    rec, life = two
    branch, direct = life.fork(12, 1, DR.SOURCES), life.fork(12, 1)
    stop = branch.closed
    codes = branch.memory.codes[:, :stop].clone()
    there = branch.memory.there[:, :stop].clone()
    direct.act(on(rec.commands[:, 11]))
    for t in range(12, 24):
        branch.act(on(rec.commands[:, t - 1]))
        direct.command, direct.memory.t = branch.command, branch.memory.t
        branch.dice.manual_seed(t)
        direct.dice.manual_seed(t)
        guessed = branch.dream(on(rec.asked[:, 11]), camera=(*rec.camera(t), rec.motion(t)))["expected"]
        one = direct.imagine(on(rec.places[:, t]))
        assert torch.equal(branch.memory.codes[:, :stop], codes)
        assert torch.equal(branch.memory.there[:, :stop], there)
        assert float((guessed - one).abs().max()) < within(1e-5, .02)


'''
    extended = orig.replace(tag, job + tag)
    patch = []
    for a, b, name in [(old, edited, "dream.py"), (orig, extended, "test_dream.py")]:
        dest = (SOURCE / name).relative_to(BASE)
        patch.extend(
            difflib.unified_diff(a.splitlines(True), b.splitlines(True), "a/" + str(dest), "b/" + str(dest))
        )
    (HERE / "hold_boundary.patch").write_text("".join("\n" if x == " \n" else x for x in patch))
    return old, edited, extended


def check():
    old, edited, extended = modifications()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    details = {}
    for name, src, filt in (("before", old, "frozen_boundary_after_the_window"), ("after", edited, "test")):
        with tempfile.TemporaryDirectory(dir=HERE / "run", prefix="test-cpu-") as temp:
            dest = Path(temp)
            for k, v in {
                "reading.py": read("reading.py"),
                "dream.py": src,
                "test_dream.py": extended,
            }.items():
                (dest / k).write_text(v)
            script = dest / "check.py"
            script.write_text(
                "import sys,pytest\nsys.path.insert(1,"
                + repr(str(HERE.parent / "20261228_aw16_motor"))
                + ")\nraise SystemExit(pytest.main(sys.argv[1:]))\n"
            )
            env = dict(
                os.environ,
                MAMBA_DETERMINISTIC="1",
                SPEED_WORLD="maze",
                CUDA_VISIBLE_DEVICES="",
                PYTHONDONTWRITEBYTECODE="1",
            )
            out = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "-q",
                    "-c",
                    "/dev/null",
                    "--rootdir",
                    temp,
                    "-p",
                    "no:cacheprovider",
                    "--basetemp",
                    str(dest / "tmp"),
                    str(dest / "test_dream.py"),
                    "--tb=short",
                    "-k",
                    filt,
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=temp,
            )
            text = out.stdout.decode()
            (HERE / "run" / f"freeze_{name}.log").write_text(text)
            details[name] = dict(
                exit=out.returncode,
                status=text.strip().splitlines()[-1],
                source=hashlib.sha256(src.encode()).hexdigest(),
            )
            print(name, details[name], flush=True)
            if name == "before":
                assert out.returncode == 1 and "branch.memory.codes" in text
            else:
                assert out.returncode == 0 and "passed" in text
    (HERE / "freeze_check.json").write_text(json.dumps(details, indent=1) + "\n")


if __name__ == "__main__":
    check()
