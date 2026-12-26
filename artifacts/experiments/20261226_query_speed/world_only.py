"""An isolated AP1-shaped update with the pilot's experience, no imitation work.

No Watcher is constructed. No secondary optimizer or private action tokens.
A single class keeps the trial logger interface. The maze's instruction and
reward stream must remain comparable with the training trajectory, including
the context of an unfinished visit. No expert commands are consulted.
"""

import inspect, json, numpy as np
from base import torch, TR, D, BASE, DIR, WORLD, MAZE

WA = TR.WA


class Assigned(D.Streams):
    """The episode order and reissued task from the pilot, with physical facts only."""

    def __init__(self, episodes, n, prefix, seed, sensor, corpora=None):
        self.dice = np.random.default_rng([seed, 1])
        self.visits = {}
        super().__init__(episodes, n, prefix, seed, sensor, corpora)

    def _pull(self, k):
        w, uid = super()._pull(k)
        lives = self.pools[k][w]
        assert len(lives) == 1
        ep = self.eps[lives[0]]
        facts = WA.facts()[ep.key]
        count = len(facts["colours"])
        goal, reward = WA.asked(facts["touched"].numpy(), count, self.dice.integers(count), self.dice)
        self.visits[uid] = dict(lives=lives, goal=goal, reward=reward)
        return w, uid

    def next(self, steps):
        c = super().next(steps)
        for row in range(len(c["world"])):
            for life in np.unique(c["episode"][row, c["valid"][row]]):
                on = c["valid"][row] & (c["episode"][row] == life)
                v = self.visits[int(life) // D.LIVES]
                ep = self.eps[v["lives"][0]]
                t = c["ts"][row, on]
                c["felt"][row, on, -3:] = WA.facts()[ep.key]["colours"].numpy()[v["goal"][t]]
                c["reward"][row, on] = v["reward"][t]
        alive = {u for _, u in self.cur} | {r[1] for h in self.hist for r in h}
        self.visits = {u: v for u, v in self.visits.items() if u in alive}
        return c

    def state(self):
        return {**super().state(), "dice": self.dice.bit_generator.state, "visits": {k: dict(v) for k, v in self.visits.items()}}

    def load_state(self, s):
        super().load_state(s)
        self.dice.bit_generator.state = s["dice"]
        self.visits = {k: dict(v) for k, v in s["visits"].items()}


Streams = Assigned if MAZE else D.Streams


class Measured:
    """Placeholders used only by the timing harness. No parameters, draws or updates."""

    def __init__(self, model):
        self.model = model
        self.motor = torch.nn.Identity()
        self.norm = 0.0
        self.dice = torch.Generator().manual_seed(1)
        self.log = []

    def state(self):
        return None

    def load_state(self, state):
        pass

    def news(self):
        return {}

    def begin(self, rate):
        pass

    def step(self, opt):
        pass


def source(s):
    for old, new in [
        ("streams = WA.Lessons(", "streams = Plain.Streams("),
        ("watcher = Watcher(model, cfg, dev, world_seed)", "watcher = Plain.Measured(model)"),
        ("gaze_credit=controller.capture(rows), aside=aside", "gaze_credit=controller.capture(rows), aside=None"),
        ("watcher.world(loss)", "fields.felt.clear()\n            loss.backward()"),
        ("watcher.learn(aside.pop(), mine, rows)", "pass"),
    ]:
        assert s.count(old) == 1, (old, s.count(old))
        s = s.replace(old, new)
    return s


def trainer(on_loaded=None):
    import sys

    ctx = {**vars(TR), "Plain": sys.modules[__name__], "loaded_check": on_loaded}
    text = source(inspect.getsource(TR.p1))
    if on_loaded is not None:
        mark = '\n    t0, u0 = time.time(), st["update"]'
        assert text.count(mark) == 1
        text = text.replace(mark, "\n    if latest.exists(): loaded_check(snapshot(), latest)" + mark)
    exec(compile(text, "<world only>", "exec"), ctx)
    return ctx["p1"]


def check():
    # Check both the cold and restored trajectory. Include new visits and the
    # long switch. The labels are checked for ABSENCE, never masked to zero.
    ck = torch.load(BASE / "ckpt_02.pt", map_location="cpu", weights_only=False, mmap=True)
    cfg = ck["cfg"]
    eps = D.load_split(cfg)["train"]
    args = eps, 16, 8, 1, cfg["memory"].get("sensor"), cfg["data"]["corpora"]
    result = {}
    if MAZE:
        meta = WA.facts()
        for e in eps:
            info = meta[e.key]
            assert len(info["colours"]) == int((info["teach"] < WA.MAZE_LOST).any(0).sum())
    for cold in (True, False):
        a, b = WA.Lessons(*args), Streams(*args)
        if not cold:
            a.load_state(ck["streams"])
            b.load_state(ck["streams"])
        frames = worlds = 0
        for n in [64, 64, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256]:
            u, v = a.next(n), b.next(n)
            assert set(v) == set(u) - ({"teach", "known", "shown"} if MAZE else {"teach"})
            for k, m in v.items():
                np.testing.assert_array_equal(m, u[k])
            frames += int(v["valid"][:, 8:].sum())
            worlds += int(v["first"][:, 8:].sum())
        result["cold" if cold else "restored"] = dict(frames=frames, starts=worlds, keys=sorted(v))
    (DIR / f"equal_streams_{WORLD}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result)


if __name__ == "__main__":
    check()
