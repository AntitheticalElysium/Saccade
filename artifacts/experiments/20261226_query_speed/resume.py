"""Cross-process restart across the actual length switch on a shortened schedule.

No writes to a live run. The test uses the pilot's checkpoint, trace and
optimizer restoration code. Independent evaluation is priced separately.
"""

from base import TR, DIR, WORLD, torch, ROOT
from variants import install
import json, sys, subprocess, tempfile, numpy as np, hashlib, dataclasses
from pathlib import Path


def fingerprint(tree):
    h = hashlib.sha256()

    def feed(v):
        if torch.is_tensor(v):
            feed(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(v, np.ndarray):
            h.update(v.tobytes())
        elif isinstance(v, (tuple, list)):
            for s in v:
                feed(s)
        elif isinstance(v, dict):
            for name, s in sorted(v.items(), key=lambda x: repr(x[0])):
                feed(name)
                feed(s)
        elif dataclasses.is_dataclass(v):
            for f in dataclasses.fields(v):
                feed(getattr(v, f.name))
        else:
            h.update(repr(v).encode())

    feed(tree)
    return h.hexdigest()


def execute(mode, root, n):
    cfg = TR.load_cfg()
    cfg["p1"].update(frames=8192, checkpoint_every_fraction=0.5)
    cfg["optimizer"]["warmup_frames"] = 2048
    cfg["memory"]["asking"]["late"] = dict.fromkeys(cfg["memory"]["asking"]["late"], 2048)
    cfg["fixation"]["predictive_eye"].update(label_after_frames=1024, label_interval=1024, bootstrap_sites=128)
    cfg["shortcut"]["bootstrap_start"] = 3
    original = TR.atomic_checkpoint

    # One recovery point is sufficient. Hash the final snapshot without writing
    # an extra half-gigabyte copy of state. The official source tests exercise both names.
    def save(ck, p):
        if p.name.startswith("ckpt_"):
            return
        update = ck["state"]["update"]
        if update == 4:
            original(ck, p)
        if update in (4, 5):
            meta = {
                name: fingerprint(ck[name])
                for name in [
                    "model",
                    "opt",
                    "streams",
                    "record",
                    "carry",
                    "cache",
                    "rng",
                    "place",
                    "state",
                    "fixation_controller",
                    "motor",
                ]
            }
            meta["trace"] = TR.file_sha256(p.parent / "predictive_gaze.bin")
            (p.parent / f"fingerprint{update}").write_text(json.dumps(meta))

    def on_loaded(ck, latest):
        before = json.loads((latest.parent / "fingerprint4").read_text())
        actual = {key: fingerprint(ck[key]) for key in before if key != "trace"}
        actual["trace"] = TR.file_sha256(latest.parent / "predictive_gaze.bin")
        verified = {k: actual[k] == v for k, v in before.items()}
        (latest.parent / "reloaded").write_text(json.dumps(verified))
        print("same checkpoint, immediately after restore", verified, flush=True)

    TR.atomic_checkpoint = save
    TR.Controller.release = lambda *a: None
    TR.monitor = lambda *a: {"g1": 0}
    torch.cuda.set_per_process_memory_fraction(0.85)
    with install(mode):
        if "world" in mode.split("+"):
            from world_only import trainer,without_teacher

            with without_teacher():trainer(on_loaded)(cfg, 1, root, updates=n, log_every=1)
        else:
            TR.p1(cfg, 1, root, updates=n, log_every=1)


def compare(mode):
    def go(path, n):
        subprocess.run([sys.executable, "-u", __file__, "child", mode, str(path), str(n)], cwd=ROOT, check=True)
        return [json.loads(q) for q in (path / "log.jsonl").read_text().splitlines()]

    def cmp(x, y):
        ret = []
        for u, v in zip(x, y, strict=True):
            assert u["steps"] == v["steps"] and u["update"] == v["update"] and u.get("motor_lessons") == v.get("motor_lessons")
            fields = ["g1", "grad_norm", "reward", "motor", "motor_grad_norm", "movement", "tsp", "cont"]
            if "world" in mode.split("+"):
                assert "motor" not in u
                fields = [k for k in fields if not k.startswith("motor")]
            ret.append({k: abs(u[k] - v[k]) / max(abs(u[k]), 1e-8) for k in fields})
        return ret

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="qs_resume_") as d:
        scores = []
        hashes = []
        for label in ("split", "whole", "second"):
            path = Path(d) / label
            if label == "split":
                go(path, 4)
            seq = [r for r in go(path, 5) if "steps" in r]
            assert [r["steps"] for r in seq] == [64, 64, 64, 64, 256]
            scores.append(seq)
            hashes.append([json.loads((path / f"fingerprint{i}").read_text()) for i in (4, 5)])
            # Only files belonging to this temporary test are removed by its context manager.
        diff = cmp(scores[1], scores[0])
        repeat = cmp(scores[1], scores[2])
        for j in range(2):
            print("hashes", j, {k: [v[j][k] == hashes[1][j][k] for v in hashes] for k in hashes[1][j]})
        print("restart", diff[-1], "repeat", repeat[-1])
        result = dict(configuration=mode, scores=scores, hashes=hashes, restart=diff, repeat=repeat)
        if "world" in mode.split("+"):
            result["restored"] = json.loads((Path(d) / "split" / "reloaded").read_text())
        (DIR / (("resume_world_" if "world" in mode.split("+") else "resume_") + WORLD + ".json")).write_text(
            json.dumps(result, indent=1) + "\n"
        )
        for j in range(2):
            for name in ["streams", "state", "rng", "trace"]:
                assert all(v[j][name] == hashes[1][j][name] for v in hashes)
        assert max(diff[-1].values()) < 0.003
        if "restored" in result:
            assert all(result["restored"].values()), result["restored"]


if __name__ == "__main__":
    if sys.argv[1] == "child":
        execute(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
    else:
        compare(sys.argv[1])
