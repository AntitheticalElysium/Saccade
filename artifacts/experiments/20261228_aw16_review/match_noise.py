"""A narrow patch for the paired examination in 851059ba. Apply only after review.
Exercise the real evaluator with noise ON, including duplicate branches.
"""

import sys, subprocess, json, types, hashlib, difflib, inspect
from pathlib import Path
from unittest.mock import patch
import torch
from types import SimpleNamespace
import recheck as R
from recheck import HOME, X, S

ROOT = HOME.parents[2]


def text_patch():
    p = Path(X.__file__).resolve()
    original = subprocess.check_output(
        ["git", "show", "851059ba:" + str(p.relative_to(ROOT))], cwd=ROOT
    ).decode()
    assert p.read_text() == original
    first = "    while st.t < frames + P:"
    assert original.count(first) == 1
    changed = original.replace(
        first,
        """    # p1_losses uses the device's default generator for shortcut levels and noise.
    # Advance it on the factual walk only. The two sittings start at the same seed.
    world_draw = torch.Generator(dev).manual_seed(42197)
    on_card = dev.type == "cuda"
    while st.t < frames + P:""",
    )
    old = next(line for line in original.splitlines() if "*after = TR.p1_losses(" in line)
    new = (
        """                with torch.random.fork_rng(devices=[dev] if on_card else []):
                    if on_card:
                        torch.cuda.set_rng_state(world_draw.get_state(), dev)
                    else:
                        torch.set_rng_state(world_draw.get_state())
    """
        + old
        + """
                    if name is None:
                        world_draw.set_state(torch.cuda.get_rng_state(dev) if on_card else torch.get_rng_state())"""
    )
    changed = changed.replace(old, new)
    path = str(p.relative_to(ROOT))
    diff = difflib.unified_diff(
        original.splitlines(True), changed.splitlines(True), "a/" + path, "b/" + path, n=2
    )
    target = HOME / "match_noise.patch"
    target.write_text("".join(v if not v.isspace() else chr(10) for v in diff))
    subprocess.run(["git", "apply", "--check", str(target)], cwd=ROOT, check=True)
    return changed


def verify_round():
    import play, train, tempfile

    with tempfile.TemporaryDirectory(dir=HOME / "run") as where:
        home = Path(where)
        latest = home / "latest.pt"
        torch.save(dict(state=dict(update=200), streams=dict(rounds=[])), latest)
        actual = play.TR.file_sha256(latest)
        f = home / "round-08"
        f.mkdir()
        mark = f / "manifest.json"
        mark.write_text(json.dumps(dict(actor="another checkpoint")))
        assert not play.played(f, latest)
        mark.write_text(json.dumps(dict(actor=actual, shards=[dict(file="games.pt")])))
        with patch.object(train, "OWN", home):
            included = train.rounds(SimpleNamespace(rounds=[]), latest)
        assert included == [f] and not (f / "games.pt").is_file()
        return dict(other_actor_rejected=True, matching_marker_without_files_accepted=True)


def run():
    source = text_patch()
    mod = types.ModuleType("alternative_examination")
    exec(compile(source, "<exam with paired world stream>", "exec"), mod.__dict__)
    episodes = R.D.Episode("artifacts/maze_v2", 2, 23, 1000, "maze-v2:2:23")
    parts = S.create(SimpleNamespace(device="cpu", smoke=True, checkpoint=None))
    with patch.object(R, "X", mod):
        account = R.replay(parts, episodes, False)
    assert all(t["equal"] for t in account["duplicate"].values()), account["duplicate"]
    assert not account["color"]["command"]["equal"]
    result = dict(code=hashlib.sha256(source.encode()).hexdigest(), paired=account, marker=verify_round())
    print(result["marker"], account["color"]["command"])
    (HOME / "matched.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    run()
