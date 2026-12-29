"""Exercise the real updated trainer, including a separately forced *fixture* eye.
The production program never overrides the release rule. Checkpoints live only in this test's temporary directory.
"""

from base import TR, torch, FAST, HERE, ROOT, configuration, install, provenance
from pathlib import Path
import tempfile, subprocess, json, sys
import numpy as np
from resume import fingerprint


def child(tag, folder, until):
    mode = FAST + ("+refresh" if tag in ("refresh", "trace") else "")
    cfg = configuration(mode)
    cfg["p1"].update(frames=8192, checkpoint_every_fraction=0.5)
    cfg["optimizer"]["warmup_frames"] = 2048
    cfg["shortcut"]["bootstrap_start"] = 3
    cfg["memory"]["asking"]["late"] = dict.fromkeys(cfg["memory"]["asking"]["late"], 2048)
    cfg["fixation"]["predictive_eye"].update(
        label_after_frames=0, label_interval=2048, bootstrap_sites=32, bootstrap_steps=12
    )
    cfg["p1"]["monitor"]["windows"] = 16

    def fixture_eye(self, model, eps, frames):
        assert self.initialized, (frames, self.labelled)
        if tag=="trace" and until==5 and frames==8192 and folder.name=="split":
            from saccade.predictive_eye import qualify
            eligible=[e for e in eps if e.T>75][:32]
            note=qualify(model,self,eligible)
            assert note["candidate"] is not None
            (HERE/"qualification_fixture.json").write_text(json.dumps(note,allow_nan=False,indent=1)+"\n")
        self.published.load_state_dict(self.candidate.state_dict())
        self.served_version = self.version
        self.mixture.fill_(self.settings["learned_share"])

    TR.Controller.release = fixture_eye
    if tag == "trace":
        TR.monitor = lambda *args, **kw: {"g1": 0.0}
    provenance()
    torch.cuda.set_per_process_memory_fraction(0.868)
    loaded = {}

    def verify(s):
        original = torch.load(folder / "latest.pt", map_location="cpu", weights_only=False, mmap=True)
        for k in ["model", "opt", "carry", "record", "streams", "cache", "place", "state", "fixation_controller", "rng"]:
            loaded[k] = fingerprint(s[k]) == fingerprint(original[k])
        print("after restoration", loaded, flush=True)
        (folder / "reload.json").write_text(json.dumps(loaded))
        assert all(loaded.values())

    from variants import replacement

    mark = '    t0, u0 = time.time(), st["update"]'
    line = next(a for a in __import__("inspect").getsource(TR.p1).splitlines() if a.startswith(mark))
    trainer = replacement(TR.p1, [(line, "    if latest.exists(): verify(snapshot())" + chr(10) + line)], verify=verify)
    with install(mode):
        trainer(cfg, 1, folder, updates=until, log_every=1)
    last = torch.load(folder / "latest.pt", map_location="cpu", mmap=True, weights_only=False)
    assert "motor" not in last and "opt" in last
    stage = torch.load(folder / "ckpt_01.pt", map_location="cpu", mmap=True, weights_only=False)
    assert stage["evaluation_only"] and "opt" not in stage
    if until == 4:
        assert fingerprint(stage["model"]) == fingerprint(last["model"])
    if until == 5:
        assert (folder / "latest.pt").samefile(folder / "ckpt_02.pt")
    assert last["fixation_controller"]["served_version"] > 0
    return 0


def trial(tag):
    sets = []
    stamps = []
    tapes = []
    from saccade.predictive_eye import TRACE

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="apverify-") as root:
        for branch in ("split", "all"):
            p = Path(root) / branch
            for n in (4, 5) if branch == "split" else (5,):
                subprocess.run([sys.executable, "-u", __file__, "child", tag, str(p), str(n)], check=True, cwd=ROOT)
            rows = [json.loads(v) for v in (p / "log.jsonl").read_text().splitlines()]
            data = [r for r in rows if "steps" in r]
            assert [r["steps"] for r in data] == [64, 64, 64, 64, 256]
            assert len([r for r in rows if "monitor" in r]) == 2
            sets.append(rows)
            ck = torch.load(p / "latest.pt", weights_only=False, map_location="cpu", mmap=True)
            stamps.append(
                {k: fingerprint(ck[k]) for k in ["rng", "state", "streams"]}
                | {"trace": TR.file_sha256(p / "predictive_gaze.bin")}
            )
            tapes.append(np.fromfile(p / "predictive_gaze.bin", dtype=TRACE))
            del ck
        a, b = [next(z for z in grp if "steps" in z and z["update"] == 5) for grp in sets]
        names = ["g1", "movement", "reward", "cont", "grad_norm", "tsp"]
        errors = {k: abs(a[k] - b[k]) / max(abs(b[k]), 1e-8) for k in names}
        out = dict(
            mode=tag,
            maximum_allocation=max(a["peak_gib"], b["peak_gib"]),
            terminal_errors=errors,
            restored=json.loads((Path(root) / "split" / "reload.json").read_text()),
            same={k: stamps[0][k] == stamps[1][k] for k in stamps[0]},
            logs=sets,
        )
        out["gaze"] = {
            k: dict(
                unequal=int(np.sum(tapes[0][k] != tapes[1][k])),
                maximum=float(np.max(np.abs(tapes[0][k].astype(float) - tapes[1][k]))),
            )
            for k in TRACE.names
        }
        print(errors, out["same"], out["gaze"], flush=True)
        (HERE / f"resume_{tag}.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        # Different optimizer trajectories can change active gazes after step 4.
        assert all(out["same"][k] for k in ("rng", "state", "streams")) and max(errors.values()) < 0.01


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
    else:
        trial(sys.argv[1])
