"""./run.sh test        # three minutes on a free card, once the plans are made"""
import json, tempfile, time
from pathlib import Path

import numpy as np
import torch
import yaml

import ahead as A
import december
import reading_order as order
import play as P
from motor import STEPS, Motor
from world import DEV, World

T, L, NONE = A.T, A.L, A.NONE
PILOT = A.RUNS / "20261224_maze_motor/first/ckpt.pt"
CFG = yaml.safe_load((Path(L.__file__).parent / "motor.yaml").read_text())


def streams(world):
    recorded, facts = L.recorded(world.cfg, "train")
    return order.streams(CFG, recorded, facts, A.Lessons, world.P)


def test_plans_are_in_step(world):
    """Over 200 updates, as the training reads them: the first command is December's lesson at every frame (asserted in Lessons.next), later ones exist, and a plan moves on with its walk: where the walker happened to
    do what the teacher said, his next word is mostly what he had planned."""
    sets, holds, moved, both = streams(world), np.zeros(STEPS), 0, 0
    L.D.gather, whole = order_gather(L.D.gather), L.D.gather
    for _ in range(200):
        for q in sets:
            c = q.next(64)
            p, on = c["plan"][:, 8:], c["world"][:, 8:]
            holds += (p < NONE).sum((0, 1))
            obeyed = (c["action"][:, 8:-1] == p[:, :-1, 0]) & (on[:, 1:] == on[:, :-1]) & (p[:, :-1, 1] < NONE) & (p[:, 1:, 0] < NONE)
            moved, both = moved + (p[:, :-1, 1] == p[:, 1:, 0])[obeyed].sum(), both + obeyed.sum()
    L.D.gather = whole
    assert holds[0] == 200 * 16 * 64 or holds[0] > 0.99 * 200 * 16 * 64, holds
    assert holds[-1] > 0.6 * holds[0] and moved / both > 0.8, (holds, moved / both)
    print(f"  {int(holds[0])} lessons, the eighth command in {100 * holds[-1] / holds[0]:.0f}%; where the walker obeyed, the next word was the planned one in {100 * moved / both:.0f}% of {both}")


def order_gather(whole):
    """Without the pictures, which this test doesn't look at."""
    def bare(episodes, recs, sensor):
        c = order.bare(episodes, recs, sensor)
        c["action"] = np.zeros_like(c["ts"])
        for i, row in enumerate(recs):
            for j, r in enumerate(row):
                if r is not None:
                    a = L.D.episode_fields(episodes[r[0]])["actions_taken"]
                    c["action"][i, j] = a[min(r[2], len(a) - 1)]
        return c
    return bare


def motors(world):
    """December's finished motor, and this one with the same weights."""
    ck = torch.load(PILOT, map_location="cpu", weights_only=False)["motor"]
    old, new = december.Motor(CFG, world.cfg).to(DEV), Motor(CFG, world.cfg).to(DEV)
    old.load_state_dict(ck)
    missing = new.load_state_dict(ck, strict=False)
    assert sorted(missing.missing_keys) == ["later.bias", "later.weight"] and not missing.unexpected_keys
    return old, new


def test_first_answer_is_decembers(world):
    """The same weights, the same lessons: the next command's logits are the same, bit for bit; and drawn from one seed, its first weights are December's."""
    torch.manual_seed(0)
    a = december.Motor(CFG, world.cfg).state_dict()
    torch.manual_seed(0)
    b = Motor(CFG, world.cfg).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a) and set(b) - set(a) == {"later.weight", "later.bias"}
    said = []
    for motor in motors(world):
        world.gen.manual_seed(1), torch.manual_seed(1)
        world.looks, world.rollouts = 0, {}
        sets = streams(world)
        c = T.tensors({k: np.concatenate([q[k] for q in (sets[0].next(64),)]) for k in ("frames", "action", "prev_action", "reward", "terminated", "first", "episode", "valid", "fixation", "ts", "world", "position", "felt")})
        state = world.begin(8, 1001 + 64 + 64)
        with torch.no_grad():
            said.append(torch.cat([motor(seen, store, T.goals(world, few, CFG["motor"]["goal_depths"]))[0] for _, few, seen, store in world.lessons(c, state, 2)]))
    assert torch.equal(*said) and said[0].abs().max() > 1


def test_learns_all_eight(world):
    """Four updates from December's weights: every distance's error falls, and the later ones move the thought itself, not only their own layer."""
    _, motor = motors(world)
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as d:
        A.OUT, A.NAME = Path(d), "try"
        (A.OUT / "try").mkdir()
        course = T.Course(CFG, world, streams(world), 64)
        opt = torch.optim.AdamW(motor.parameters(), 1e-3, (0.9, 0.98), weight_decay=0.01)
        nats = []
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            before = course.tally.copy()
            course(motor)
            n, _, x = course.tally - before
            nats.append(x / n)
            assert motor.later.weight.grad.abs().sum() > 0 and motor.layers[0].attn.qkv.weight.grad.abs().sum() > 0
            torch.nn.utils.clip_grad_norm_(motor.parameters(), 1.0)
            opt.step()
    nats = np.array(nats)
    assert abs(nats[0, 1:] - np.log(6)).max() < 0.05, nats[0]            # nothing known of the later ones at first
    assert (nats[-3:].mean(0)[1:] < nats[0, 1:] - 0.1).all(), nats
    print("  nats per distance, first update", nats[0].round(2).tolist(), "last three", nats[-3:].mean(0).round(2).tolist(), f"; {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")


def test_plays_as_december(world):
    """The same weights play the same game, step by step."""
    did = []
    for motor in motors(world):
        world.gen.manual_seed(2)
        world.looks, world.rollouts = 0, {}
        g = P.play(world, motor.eval(), CFG["motor"]["goal_depths"], [(9, 9_000_000), (9, 9_000_001)], 60)
        did.append(np.stack([x["fields"]["actions_taken"].numpy() for x in g]))
    assert np.array_equal(*did) and len(np.unique(did[0])) > 2


if __name__ == "__main__":
    w = World(CFG["world"]["checkpoint"], 0)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            tic = time.time()
            f(w)
            print(f"{name}: passes ({time.time() - tic:.0f} s)", flush=True)
