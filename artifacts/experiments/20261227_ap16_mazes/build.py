"""AP1.6's package: the mazes' agent with one way of asking (20261225_grown_together/arm/maze), with the repairs of the Craftax AP1 of 27 December (Codex, 20261227_ap1_shared/build.py, the same edits), without
the motor, and with Mamba asking in rounds. Every change is an exact, asserted replacement. Nothing outside this folder is written.

    .venv/bin/python build.py        # -> arm/maze/saccade/, package.json
"""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREV, PINNED = HERE.parent / "20261225_grown_together/arm/maze/saccade", HERE.parent / "20261226_query_speed/base.sha256"
DEST = HERE / "arm/maze/saccade"
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def make():
    pinned = {Path(rel).name: digest for digest, rel in (l.split() for l in PINNED.read_text().splitlines()) if (ROOT / rel).parent == PREV}
    files = {n: (PREV / n).read_text() for n in pinned}
    assert "space.py" in files and all(sha(PREV / n) == d for n, d in pinned.items())

    def swap(name, old, new, n=1):
        assert files[name].count(old) == n, (name, files[name].count(old), old[:90])
        files[name] = files[name].replace(old, new)

    def line(name, start, new=None):
        """The one line that starts so: another in its place, or none."""
        found = [l for l in files[name].splitlines(True) if l.strip().startswith(start)]
        assert len(found) == 1, (name, len(found), start)
        swap(name, found[0], new + "\n" if new else "")

    def span(name, start, end, new):
        """From `start` up to, not including, `end`."""
        s = files[name]
        assert s.count(start) == 1, (name, s.count(start), start)
        i = s.index(start)
        files[name] = s[:i] + new + s[s.index(end, i):]
    a, m, t, y = "asking.py", "model.py", "train.py", "m0.yaml"

    # 1. The command carried out at each moment, known with what came of it, in the place of the test organ
    swap(a, 'NEXT = ("came", "surprised")', 'NEXT = ("came", "surprised", "executed")')
    swap(m, 'broken=a["broken"]', "executed=self.actions + 1")
    line(m, "dice = torch.Generator(P.p.device)")
    line(m, "broken=torch.randn", '                     executed=F.pad(F.one_hot(c["prev_action"][:, prefix + 1:] + 1, self.actions + 1), (0, 0, 0, 1)))')
    swap(m, "surprised=surprise)", 'surprised=surprise,\n                    executed=F.one_hot(c["prev_action"][:, at] + 1, self.actions + 1))')
    swap(m, "and how that surprised, arrive", "the command that led to it and how it surprised, arrive")
    swap(t, '("reward", "terminated", "first")} |', '("reward", "terminated", "first", "prev_action")} |')
    swap(t, 'for n in ("reward", "terminated", "first", "valid")}', 'for n in ("reward", "terminated", "first", "valid", "prev_action")}')
    line(y, "late: {came:", "    late: {came: 2560000, surprised: 2560000}   # frames after which organs join: what came of each moment, and how it surprised")
    line(y, "broken:")

    # 2. How codes are spread is learned from an update only once all of its streams have been read
    swap(a, "    @torch.no_grad()\n    def observe(self, name, x, there=None):", '''    @torch.no_grad()
    def observe(self, name, x, there=None):
        """Set aside until every reader of this update, and its backward pass, is done (publish)."""
        if self.watching:
            self.pending = [*getattr(self, "pending", ()), (name, x.detach(), there)]

    @torch.no_grad()
    def publish(self):
        assert self.watching
        for seen in getattr(self, "pending", ()):
            self.learn(*seen)
        self.pending, self.watching = [], False

    @torch.no_grad()
    def learn(self, name, x, there=None):''')
    swap(t, "        fields.watching = False\n        place.t += S", "        fields.publish()\n        place.t += S")

    # 3. No motor, and nobody to imitate: the recorded play, with the instructions and rewards it was given
    swap(t, "from saccade import data as D, model as M, watch as WA, space as SP\nfrom saccade.motor import Watcher", "from saccade import data as D, model as M, space as SP")
    swap(t, '("asking.py", "motor.py", "watch.py", "space.py",', '("asking.py", "space.py",')
    line(t, "streams = WA.Lessons", '    streams = D.Streams(eps, d["streams"], P, seed=world_seed, sensor=None, corpora=d["corpora"])')
    line(t, "watcher = Watcher")
    swap(t, ', watcher.load_state(ck["motor"])', "")
    swap(t, ', "motor": watcher.state()', "")
    swap(t, "logs, aside = [], []", "logs = []")
    line(t, "watcher.begin(f)")
    swap(t, ", aside=aside)", ")")
    line(t, "watcher.world(loss)", "            fields.felt.clear()\n            loss.backward()")
    line(t, "watcher.learn(aside")
    line(t, "watcher.step(opt)")
    swap(t, ", **watcher.news(),", ",")
    line(y, "motor:                                        # AW1's motor tokens", "motor:                                        # asleep: settings for AW1")

    # 4. The numbered checkpoints are for reading; `latest`, and the last one, hold all that a training needs to go on
    swap(t, "    torch.save(state, partial)\n    os.replace(partial, path)", '''    if path.name.startswith("ckpt_"):
        eye = {k: v for k, v in state["fixation_controller"].items() if k not in ("optimizer", "buffer", "anchor")}
        state = {k: state[k] for k in ("cfg", "world_seed", "state", "model", "provenance")} | {"evaluation_only": True, "fixation_controller": eye}
    with partial.open("wb") as h:
        torch.save(state, h)
        h.flush(), os.fsync(h.fileno())
    os.replace(partial, path)''')
    swap(t, "            atomic_checkpoint(ck, latest)\n            mon =", '''            atomic_checkpoint(ck, latest)
            if st["frames"] >= total:                                    # the last one is the whole state, under both names
                last, link = out_dir / f"ckpt_{st['next_ckpt']:02d}.pt", out_dir / "last.link"
                link.unlink(missing_ok=True)
                os.link(latest, link)
                os.replace(link, last)
            del ck
            mon =''')
    swap(y, "out_dir: artifacts/saccade_asking_maze", "out_dir: artifacts/saccade_ap16_maze")

    # 5. Mamba asks in rounds (20261227_mamba_rounds): a question formed below the place where answers enter never hears one
    line(y, "layer: 3                                # before the 4th of 6 layers, where its old memory was read (20261223_mamba_write_depth)", """      layers: [3, 4, 5]                       # a round before its 4th, 5th and 6th layer: the first where its old memory was read (20261223_mamba_write_depth); a later one hears what
                                              # came back before it, in this step and in earlier ones (20261227_mamba_rounds)""")
    line(y, "values: 64", "      values: 64                              # what each round reads of a moment, in numbers: as many as the denoiser's notes")
    swap(m, '''        return Past(self.key, self.what, torch.where(fresh[:, None], -1, self.born), self.now)
''', '''        return Past(self.key, self.what, torch.where(fresh[:, None], -1, self.born), self.now)

    def after(self, steps, fresh=None):
        """The past for the frames that follow `steps` more; fresh [B, steps]: those that start a world."""
        return Past(self.key, self.what, self.born if fresh is None else torch.where(fresh.any(1, keepdim=True), -1, self.born), self.now + steps)
''')
    span(m, '    """How Mamba asks the memory (EYE_AND_MEMORY.md, One way of asking).', "    def __init__(self, W, cfg, fields):", '''    """How Mamba asks the memory (EYE_AND_MEMORY.md, One way of asking), in rounds: before each of `layers`, every percept token asks all the earlier moments of its world (in training,
    those before the chunk, whose frames are computed at once), with questions and a read-in of that round's own. The first round is formed below the place where answers enter, so it
    hears none; a later one has heard the rounds before it, in this step and in the steps before (20261227_mamba_rounds). At first its questions hold nothing, so each blends the whole
    past, over a span of its own (what served best in 20261223_own_errors); what to put in them, to ask in moments like this one, is learned. Each round reads its own view of a
    moment, as the denoiser's do, made from what the organs delivered, at the time of asking: nothing has to be learned about writing. It is told how strong the match was and how
    old. The answers enter through a small network that starts at zero."""

''')
    span(m, '        self.layer, self.fields, self.room = m["layer"], [fields], 1', "    def nothing(self, n, device, rows=1):", '''        self.layers, self.fields, self.room = m["layers"], [fields], 1   # (in a list: the key is the memory's, not Mamba's); room: rows of a past of constant size
        self.view = nn.Linear(sum(fields.moments.values()), len(self.layers) * m["values"])   # what each round reads of a moment, side by side
        self.question = nn.ModuleList(AS.Question(W, [a["view_moment"]] * (a["slots"] * a["views"]), m["heads"], m) for _ in self.layers)
        self.read = nn.ModuleList(nn.Sequential(nn.Linear(W + m["heads"] * (m["values"] + 2), m["hidden"]), nn.SiLU(), nn.Linear(m["hidden"], W)) for _ in self.layers)
        for r in self.read:
            nn.init.zeros_(r[-1].weight), nn.init.zeros_(r[-1].bias)

''')
    swap(m, "Past(torch.zeros(n, rows, self.question.D, device=device)", "Past(torch.zeros(n, rows, self.question[0].D, device=device)")
    swap(m, '''    def forward(self, x, past, fresh=None):
        """The residual stream x [B, 2 T, W] of (percept, action) pairs -> x with the answers added to the percepts, and the past for the frames after these. fresh [B, T]: the
        frames that start a world."""''', '''    def forward(self, x, past, fresh, k):
        """Round k: the residual stream x [B, 2 T, W] of (percept, action) pairs -> x with the answers added to the percepts. fresh [B, T]: the frames that start a world."""''')
    swap(m, "args = p, past.key, past.what, past.born, past.now, gone\n", "args = p, past.key, past.what, past.born, past.now, gone, k\n")
    swap(m, "return torch.stack([p, a], 2).flatten(1, 2).to(x.dtype), Past(past.key, past.what, torch.where(gone[:, -1:], -1, past.born), past.now + p.shape[1])",
         "return torch.stack([p, a], 2).flatten(1, 2).to(x.dtype)")
    swap(m, '''    def ask(self, p, key, what, born, now, gone):
        """The percepts p [B, T, W] ask; gone [B, T]: whether another world has begun since. -> what they add to themselves."""
        q = self.question
''', '''    def ask(self, p, key, what, born, now, gone, k):
        """The percepts p [B, T, W] ask, in round k; gone [B, T]: whether another world has begun since. -> what they add to themselves."""
        q, what = self.question[k], what.unflatten(-1, (len(self.layers), -1))[:, :, k]
''')
    swap(m, "        return self.read(torch.cat([q.norm(p), told.flatten(-2)], -1))\n", "        return self.read[k](torch.cat([q.norm(p), told.flatten(-2)], -1))\n")
    swap(m, "a list that receives every pass's questions and what they weigh, when someone wants to look at them\n\n\nclass SpatialFusion", "a list that receives every round's questions and what they weigh, when someone wants to look at them\n\n\nclass SpatialFusion")
    swap(m, '''            if i == self.recollection.layer:
                x, past = self.recollection(x, carry[-1], fresh)
''', '''            if i in self.recollection.layers:
                x = self.recollection(x, carry[-1], fresh, self.recollection.layers.index(i))
''')
    swap(m, "        return self.final_norm(x), (*out, past)\n", "        return self.final_norm(x), (*out, carry[-1].after(x.shape[1] // 2, fresh))\n")

    assert not any(w in files[t] for w in ("watcher", "WA.", "import Watcher")) and "broken" not in files[m] + files[y] and "recollection.layer:" not in files[m]
    DEST.mkdir(parents=True, exist_ok=True)
    for n, s in files.items():
        (DEST / n).write_text(s)
    (HERE / "package.json").write_text(json.dumps({n: sha(DEST / n) for n in sorted(files)}, indent=1) + "\n")
    print("built", DEST)


if __name__ == "__main__":
    make()
