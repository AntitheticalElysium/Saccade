"""AW1.6, the watching run (AGENT.md, decision 3 item 8): AP1.6's training goes on from its last state, at its final rate, and beside it the motor learns to do as its teacher says. Nothing goes back from
the motor to the world.

    train.py N        # until AW1.6's update N: from AP1.6's end, or from its own last save. It takes in the rounds of its own games that it finds (play.py), and saves. launch.sh calls it, stage by stage;
                      # a stage that is done already is left alone

EDITS are all that differs from the trainer that trained AP1.6 (its package's train.p1), the same changes that made AW1 of it in saccade/train.py. They are made once the speed-ups are on: the copy that they
make would otherwise keep the plain losses.
"""
import os, shutil, sys, time

from aw16 import BASE, HERE, MO, OWN, PARENT, SET, TR, chosen, pin, settings, torch
from lessons import Lessons
from play import played
from saccade.watch import FACTS
from variants import replacement

EDITS = [
    # it begins at a parent's end, or goes on from its own save; `updates` counts from there
    ("def p1(cfg, world_seed, out_dir: Path, updates=None,", "def p1(cfg, world_seed, out_dir: Path, parent, updates=None,"),
    ('    provenance = {**run_provenance(cfg), "kernels": pin_kernels()}\n', '    theirs, m = run_provenance(cfg), cfg["motor"]\n    provenance = {**identity(theirs, parent), "kernels": pin_kernels()}\n'),
    ('    streams = D.Streams(eps, d["streams"], P, seed=world_seed, sensor=None, corpora=d["corpora"])\n', '    streams = Lessons(eps, d["streams"], P, seed=world_seed, sensor=None, corpora=d["corpora"])\n'),
    ('''    latest = out_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, weights_only=False, map_location=dev)
        validate_resume(ck, cfg, world_seed, provenance)
''', '''    latest, watcher = out_dir / "latest.pt", Watcher(model, cfg, dev, world_seed)
    if True:                                                             # (whatever follows keeps its place in the text)
        ck = torch.load(latest if latest.exists() else parent, weights_only=False, map_location=dev)
        if latest.exists():
            validate_resume(ck, cfg, world_seed, provenance)
            watcher.load_state(ck["motor"])
        else:                                                            # AW1 begins: the parent's world, optimizer, games, memory and eye, with logs of its own
            validate_resume({**ck, "cfg": {**ck["cfg"], "motor": m}}, cfg, world_seed, theirs)
            assert ck["state"]["frames"] >= cfg["p1"]["frames"], "AW1 begins where an AP1 has ended"
            ck["state"] = {**ck["state"], "next_ckpt": 1, "from": ck["state"]["frames"], "began": ck["state"]["update"]}
            ck["fixation_controller"].update(trace_rows=0, log_bytes=0)
'''),
    ('    total, every = cfg["p1"]["frames"], cfg["p1"]["frames"] * cfg["p1"]["checkpoint_every_fraction"]\n', '''    for folder in rounds(streams, latest):
        streams.join(folder, reads)
        print("its own games join:", folder, flush=True)
    total, every = st["from"] + m["frames"], m["frames"] * m["checkpoint_every_fraction"]
'''),
    ('              "fixation_controller": controller.state()}\n        return ck', '              "fixation_controller": controller.state(), "motor": watcher.state()}\n        return ck'),
    ('(updates is None or st["update"] < updates):', '(updates is None or st["update"] - st["began"] < updates):'),
    # the short blocks to the end, in the motor's microbatches
    ('        S = steps or (d["chunk_steps"][0] if st["frames"] < total / 2 else d["chunk_steps"][1])\n', '        S = steps or d["chunk_steps"][0]\n'),
    ('        micro = d["accumulate_at_64"] if S == d["chunk_steps"][0] else d["accumulate_at_256"]\n', '        micro = m["accumulate"]\n'),
    # the motor watches
    ('        at_checkpoint = checkpoints and st["frames"] + int(', '        watcher.begin(chunk, st["frames"] - st["from"] + S * d["streams"])\n        at_checkpoint = checkpoints and st["frames"] - st["from"] + int('),
    ("            mine = place.lanes(slice(rows[0], rows[-1] + 1)) ", "            mine, aside = place.lanes(slice(rows[0], rows[-1] + 1)), [] "),
    ("                mine, gaze_credit=controller.capture(rows))\n", "                mine, gaze_credit=controller.capture(rows), aside=aside)\n"),
    ("            logs.append({k: float(v.detach()) for k, v in terms.items()})\n", "            logs.append({k: float(v.detach()) for k, v in terms.items()})\n            watcher.learn(aside[0], mine, rows)\n"),
    ("        del terms, carry_new, loss, mine\n", "        del terms, carry_new, loss, mine, aside\n        news = watcher.step()\n"),
    ("                   **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]},\n", "                   **{k: float(np.mean([l[k] for l in logs])) for k in logs[0]}, **news,\n"),
    # it saves at the end of a stage too
    ('        if checkpoints and st["frames"] >= st["next_ckpt"] * every:\n', '        if checkpoints and st["frames"] - st["from"] >= st["next_ckpt"] * every:\n'),
    ("            st[\"next_ckpt\"] += 1\n    return model", "            st[\"next_ckpt\"] += 1\n    if checkpoints and st[\"frames\"] < total:\n        atomic_checkpoint(snapshot(), latest)\n    return model"),
]
KEPT = [('("cfg", "world_seed", "state", "model", "provenance")', '("cfg", "world_seed", "state", "model", "provenance", "motor")')]      # what a numbered checkpoint, for reading only, holds


def identity(theirs, parent):
    """What the run hangs on: AP1.6's sources and speed-ups (theirs), AW1.6's own, the simulator and the teacher in it, what he said of the recorded games, and the parent."""
    near = HERE.parent
    mine = [HERE / n for n in ("aw16.py", "aw16.yaml", "lessons.py", "train.py", "live.py", "play.py", "arm/motor.py")] + [FACTS, parent, near / "20261224_maze_motor/sim.py",
            near / "20261224_maze_teacher/teacher.py", near / "20261224_maze_score/players.py", near / "20261223_maze_judge/collect.py", near / "20261223_maze_judge/panel.py"]
    return {**theirs, "source_sha256": {**theirs["source_sha256"], **{f"aw16/{p.name}": TR.file_sha256(p) for p in mine}}}


def rounds(streams, last):
    """The rounds of its own games that it hasn't had: those that the save it starts from has played (play.py, played)."""
    return [d for d in sorted(OWN.glob("round-*")) if str(d) not in streams.rounds and last.exists() and played(d, last)]


def trainer(*more, **names):
    """The trainer, from whatever train.p1 calls at this moment. more, names: the tests' own changes."""
    return replacement(TR.p1, [*EDITS, *more], **{**dict(Lessons=Lessons, Watcher=MO.Watcher, identity=identity, rounds=rounds, reads=SET["own_games"]["reads"],
                                                         atomic_checkpoint=replacement(TR.atomic_checkpoint, KEPT)), **names})


if __name__ == "__main__":
    until, last = int(sys.argv[1]), BASE / "latest.pt"
    if last.exists():
        done = torch.load(last, map_location="cpu", weights_only=False, mmap=True)["state"]
        if done["update"] - done["began"] >= until:
            sys.exit(0)
    assert os.environ.get("MAMBA_DETERMINISTIC") == "1" and PARENT.exists() and shutil.disk_usage(HERE).free > 8 * 2 ** 30
    assert last.exists() or not list(OWN.glob("round-*")), f"{OWN} holds the games of another run"
    torch.cuda.set_per_process_memory_fraction(.868)                     # (as AP1.6)
    pin()
    print("AW1.6, until update", until, time.strftime("%F %T"), flush=True)
    with chosen():
        trainer()(settings(), 1, BASE, PARENT, updates=until)
