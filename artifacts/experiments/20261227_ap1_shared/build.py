"""Generate the pinned Craftax experiment privately. No edits to its parent or canonical package."""

import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREV = HERE.parent / "20261225_grown_together" / "arm" / "craftax" / "saccade"
FAST = HERE.parent / "20261226_query_speed"
DEST = HERE / "arm" / "craftax" / "saccade"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make():
    files = {}
    for line in (FAST / "base.sha256").read_text().splitlines():
        digest, rel = line.split()
        old = ROOT / rel
        if old.parent != PREV:
            continue
        assert sha(old) == digest, rel
        files[old.name] = old.read_text()

    def swap(name, a, b, n=1):
        assert files[name].count(a) == n, (name, repr(a), files[name].count(a))
        files[name] = files[name].replace(a, b)

    def line(name, text, new):
        lines = [s for s in files[name].splitlines() if s.strip().startswith(text)]
        assert len(lines) == 1, (text, lines)
        swap(name, lines[0] + "\n", (new + "\n") if new else "")

    a, m, t = "asking.py", "model.py", "train.py"
    swap(a, 'NEXT = ("came", "surprised")', 'NEXT = ("came", "surprised", "executed")')
    swap(
        a,
        "    @torch.no_grad()\n    def observe(self, name, x, there=None):",
        """    @torch.no_grad()
    def observe(self, name, x, there=None):
        if not self.watching:
            return
        if not hasattr(self, "_pending"):
            self._pending = []
        self._pending.append((name, x.detach(), there))

    @torch.no_grad()
    def publish(self):
        # All current readers have finished, including the backward replay.
        # Preserve the original microbatch order and EMA update count.
        assert self.watching
        for args in getattr(self, "_pending", ()):
            self._update(*args)
        self._pending = []
        self.watching = False

    @torch.no_grad()
    def _update(self, name, x, there=None):""",
    )
    swap(m, 'broken=a["broken"]', "executed=self.actions + 1")
    line(m, "dice = torch.Generator(P.p.device)", None)
    line(
        m,
        "broken=torch.randn",
        """                     executed=F.pad(F.one_hot(c["prev_action"][:, prefix + 1:] + 1, self.actions + 1), (0, 0, 0, 1)))""",
    )
    swap(
        m,
        "surprised=surprise)",
        'surprised=surprise,\n                    executed=F.one_hot(c["prev_action"][:, at] + 1, self.actions + 1))',
    )
    swap(m, "and how that surprised, arrive", "its generating command and how that surprised arrive")
    swap(
        t,
        "from saccade import data as D, model as M, watch as WA\nfrom saccade.motor import Watcher",
        "from saccade import data as D, model as M",
    )
    swap(t, '"asking.py", "motor.py", "watch.py",', '"asking.py",')
    swap(t, '("reward", "terminated", "first")} |', '("reward", "terminated", "first", "prev_action")} |')
    swap(
        t,
        'for n in ("reward", "terminated", "first", "valid")}',
        'for n in ("reward", "terminated", "first", "valid", "prev_action")}',
    )
    line(
        t,
        "streams = WA.Lessons",
        """    streams = D.Streams(eps, d["streams"], P, seed=world_seed, sensor=cfg["memory"]["sensor"], corpora=d["corpora"])""",
    )
    line(t, "watcher = Watcher", None)
    swap(t, ', watcher.load_state(ck["motor"])', "")
    swap(t, ', "motor": watcher.state()', "")
    swap(t, "logs, aside = [], []", "logs = []")
    line(t, "watcher.begin(f)", None)
    swap(t, ", aside=aside)", " )")
    line(t, "watcher.world(loss)", "            fields.felt.clear()\n            loss.backward()")
    line(t, "watcher.learn(aside", None)
    line(t, "watcher.step(opt)", None)
    swap(t, ", **watcher.news(),", ",")
    swap(t, "        fields.watching = False\n        place.t += S", "        fields.publish()\n        place.t += S")
    assert "watcher." not in files[t]
    # Store exact training state in latest. An evaluation copy of a checkpoint
    # has the trained weights and the eye, but no duplicate optimizer and game history.
    swap(
        t,
        "    torch.save(state, partial)\n    os.replace(partial, path)",
        """    if path.name.startswith("ckpt_"):
        eye = state["fixation_controller"]
        state = {k: state[k] for k in ("cfg", "world_seed", "state", "model", "provenance")} | {
            "evaluation_only": True,
            "fixation_controller": {k: v for k,v in eye.items() if k not in ("optimizer","buffer","anchor")}}
    with partial.open("wb") as h:
        torch.save(state,h)
        h.flush()
        os.fsync(h.fileno())
    os.replace(partial, path)""",
    )
    swap(
        t,
        "            atomic_checkpoint(ck, latest)\n            mon =",
        """            atomic_checkpoint(ck, latest)
            if st["frames"] >= total:
                # Both names resolve to the complete, final AW1 starting state.
                stage = out_dir / f"ckpt_{st['next_ckpt']:02d}.pt"
                link = stage.with_suffix(".link")
                link.unlink(missing_ok=True)
                os.link(latest,link)
                os.replace(link,stage)
            del ck
            mon =""",
    )
    line("m0.yaml", "late: {came:", "    late: {came: 2560000, surprised: 2560000}")
    line("m0.yaml", "broken:", None)
    swap("m0.yaml", "out_dir: artifacts/saccade_asking_craftax", "out_dir: artifacts/saccade_ap1_shared_craftax")
    swap(
        "m0.yaml",
        next(s for s in files["m0.yaml"].splitlines() if s.startswith("motor:")),
        "motor:                                        # dormant settings for later actor experiments",
    )
    DEST.mkdir(parents=True, exist_ok=True)
    info = {}
    for name, text in files.items():
        path = DEST / name
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        info[name] = sha(path)
    (HERE / "package.json").write_text(json.dumps(info, sort_keys=True, indent=1) + "\n")
    print(DEST, sorted(info))


if __name__ == "__main__":
    make()
