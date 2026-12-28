"""A minimal, unapplied addition to 4cf4db12. Simulate interrupted publication
and payload deletion only inside a private temporary directory.
"""

from pathlib import Path
import tempfile, difflib, types, json, hashlib, ast

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "20261228_aw16_motor"
BASE = PARENT.parents[2]


def guard():
    # Validate with ordinary files. Stub only the actor digest and immediate test payload.
    src = {k: (PARENT / f"{k}.py").read_text() for k in ("play", "lessons")}
    old = '    return kept.exists() and json.loads(kept.read_text())["actor"] == TR.file_sha256(last)'
    new = """    if not kept.exists() or json.loads(kept.read_text())["actor"] != TR.file_sha256(last):
        return False
    from lessons import require_round
    require_round(folder)
    return True"""
    helper = """
def require_round(folder):
    for name in ("manifest.json", "games.pt", "facts.pt"):
        file = Path(folder) / name
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"Incomplete AW1.6 round, restore the original files before resuming. Missing or empty {file}")


"""
    step = '        for i, f in enumerate(torch.load(Path(folder) / "facts.pt")):'
    assert src["play"].count(old) == src["lessons"].count(step) == src["lessons"].count("class Lessons(") == 1
    edited = {
        "play": src["play"].replace(old, new),
        "lessons": src["lessons"]
        .replace("class Lessons(", helper.lstrip() + "class Lessons(")
        .replace(step, "        require_round(folder)\n" + step),
    }
    changes = []
    for k, v in edited.items():
        location = (PARENT / f"{k}.py").relative_to(BASE)
        compile(v, k, "exec")
        changes += list(
            difflib.unified_diff(
                src[k].splitlines(keepends=True),
                v.splitlines(keepends=True),
                f"a/{location}",
                f"b/{location}",
            )
        )
    (HERE / "verify_round.patch").write_text("".join(changes).replace("\n \n", "\n\n").replace("\n \n", "\n\n"))

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    fixture = dict(
        Path=Path,
        TR=types.SimpleNamespace(file_sha256=digest),
        json=json,
        torch=types.SimpleNamespace(load=lambda x: []),
    )
    for k, v in edited.items():
        for fn in ast.walk(ast.parse(v)):
            if isinstance(fn, ast.FunctionDef) and fn.name in ("require_round", "played", "register"):
                exec(compile(ast.Module(body=[fn], type_ignores=[]), k, "exec"), fixture)
    import sys

    sys.modules["lessons"] = types.SimpleNamespace(require_round=fixture["require_round"])
    results = {}
    with tempfile.TemporaryDirectory(prefix="marker-", dir=HERE / "run") as temp:
        root = Path(temp)
        folder = root / "round-01"
        part = root / "playing"
        last = root / "last"
        last.write_bytes(b"actor")
        part.mkdir()
        (part / "manifest.json").write_text(json.dumps(dict(actor=digest(last))))
        for k in ("facts.pt", "games.pt"):
            (part / k).write_bytes(b"synthetic")
        played = fixture["played"]
        register = lambda: fixture["register"](types.SimpleNamespace(rounds=[]), folder)
        results["unpublished"] = not played(folder, last)
        part.rename(folder)
        results["published"] = played(folder, last) and register() == []
        last.write_bytes(b"another")
        results["actor"] = not played(folder, last)
        last.write_bytes(b"actor")
        for k in ("facts.pt", "games.pt"):
            file = folder / k
            for how in ("gone", "empty"):
                if how == "gone":
                    file.unlink()
                else:
                    file.touch()
                for name, fn in [("play", lambda: played(folder, last)), ("resume", register)]:
                    try:
                        fn()
                    except FileNotFoundError as err:
                        results[f"{k}-{how}-{name}"] = k in str(err)
                    else:
                        raise AssertionError(name)
            file.write_bytes(b"synthetic")
    assert len(results) == 11 and all(results.values())
    (HERE / "payload.json").write_text(json.dumps(results, indent=1) + "\n")
    print("passed", len(results))


if __name__ == "__main__":
    guard()
