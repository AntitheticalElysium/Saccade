"""Tests on TRAIN lanes. Serialized restart, future/episode isolation, held-action timing and load."""

from pilot import prepare, update, clock
from access import Agent, Bank, S, SEED, RUN, ROOT, torch, M, np, DEV, json, copy
from live import acquire, branch
import sys, gc


def train_step(agent, lanes):
    b = Bank(agent, lanes)
    x = update(b, 0, 0, SEED, 4)
    print("first", x, flush=True)
    y = update(b, S, 1, SEED + 5000, 4)
    print("second", y, flush=True)
    return b, x, y


def pack(b):
    data = {
        k: getattr(b, k)
        for k in [
            "bp",
            "post",
            "g",
            "fix",
            "obs",
            "val",
            "look",
            "sensor",
            "carry",
            "next",
            "record",
            "rtrain",
            "filled",
        ]
    }
    return dict(worlds=b.ws, agent=b.agent.snapshot(), bank=data)


def unpack(a, path):
    d = torch.load(path, weights_only=False, map_location=DEV)
    a.restore(d["agent"])
    b = Bank(a, d["worlds"])
    for k, v in d["bank"].items():
        setattr(b, k, v)
    return b


@torch.no_grad()
def test(a, path):
    b = unpack(a, path)
    start = b.filled
    expected = acquire(b, start, 200311)
    alt = unpack(a, path)
    alt.frames[:, start + 15 :] = 0
    alt.p[:, start + 15 :] = 2
    alt.v[:, start + 15 :] = 1
    alt.act[:, start + 14 :] = 1
    other = acquire(alt, start, 200311)
    # Current action enters after the gaze and percept update. Future coarse content cannot influence this time.
    torch.testing.assert_close(expected.prob[:, :15], other.prob[:, :15], atol=0, rtol=0)
    torch.testing.assert_close(b.post[:, start : start + 15], alt.post[:, start : start + 15], atol=0, rtol=0)
    assert not torch.equal(b.next, alt.next)
    # A fresh history and loaded weights: cut only future targets, leaving actual gaze and earlier evidence fixed.
    idx = b.rows[:2]
    a.m.eval()
    _, q, _ = branch(b, expected, idx, b.rtrain[idx], SEED, False)
    b.frames[:, start + 14 :] = 0
    b.p[:, start + 14 :] = -1.0
    b.sensor[:, start + 14 :] = 1.0
    b.bp[:, start + 14 :] = 1.0
    b.val[:, start + 14 :] = 0
    b.previous[:, start + 15 :] = 0.0
    _, r, _ = branch(b, expected, idx, b.rtrain[idx], SEED, False)
    torch.testing.assert_close(q.coarse[:, :14], r.coarse[:, :14], rtol=0, atol=0)
    torch.testing.assert_close(q.correct[:, :14], r.correct[:, :14], rtol=0, atol=0)
    assert not torch.equal(q.coarse, r.coarse)
    a.m.train()
    print("causality ok", flush=True)


def run():
    prepare()
    a = Agent("copy")
    a.check = True
    b, x, y = train_step(a, list(range(504, 508)))
    for k in ["eye", "physical", "belief", "write", "place", "den", "body"]:
        assert y["grad_" + k] > 0
    assert x["grad_belief"] == 0
    path = RUN / "test_resume.pt"
    torch.save(pack(b), path)
    test(a, path)
    del b
    a.check = False
    b = unpack(a, path)
    one = update(b, 64, 2, 50033, 4)
    old = b.next.clone()
    trace = b.fix[:, 64:96].clone()
    q = unpack(a, path)
    two = update(q, 64, 2, 50033, 4)
    torch.testing.assert_close(trace, q.fix[:, 64:96], rtol=0, atol=0)
    torch.testing.assert_close(old, q.next, atol=0, rtol=0)
    assert one["g1"] == two["g1"]
    print("resume ok", one["g1"], two["g1"], flush=True)
    # Longest-prefix cost and gradient path.
    del b
    a.check = True
    with torch.no_grad():
        for t in range(96, 480, 32):
            acquire(q, t, t + 400)
        # State of the record at the *start* of the eight-frame prefix.
        record = a.m.record.zero(q.b, DEV)
        for k in range(0, 472, 64):
            j = slice(k, min(k + 64, 472))
            record = a.m.record.scan(q.p[:, j], q.first[:, j], record)[1][:, -1].clone()
        q.rtrain = record
    late = update(q, 480, 15, 1773, 4)
    print("late", late, flush=True)
    assert late["replay_max"] < 0.03
    (ROOT / "checks.json").write_text(
        json.dumps(dict(first=x, second=y, late=late, before_resume=one, after_resume=two), indent=1) + "\n"
    )


if __name__ == "__main__":
    run()
