"""Verify the projected sampler against both saved NumPy streams at update 5,000. No trainer or environment."""

import os, sys
import numpy as np
from paired import D, G, dump
from schedule import plan, get_asked, BASE, read

assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
sys.path[:0] = [str(D.parent / "20261225_grown_together/arm/maze")]
allowed = os.sched_getaffinity(0)
os.sched_setaffinity(0, {max(allowed)})
import torch

os.sched_setaffinity(0, allowed)
from saccade import model as M


def main():
    ck = torch.load(
        D.parents[2] / "artifacts/saccade_asking_maze/p1_world1/ckpt_02.pt",
        mmap=True,
        map_location="cpu",
        weights_only=False,
    )
    assert ck["state"]["update"] == 5000
    s = ck["streams"]
    cfg = ck["cfg"]
    assert cfg["data"]["chunk_steps"][0] == 64 and cfg["motor"]["watches"] == 0.5
    assert cfg["p1"]["frames"] // 2 > 10000 * 1024
    n, order = plan()
    assert n == 5000 and len(s["queue"]) == 1 and s["uid"] == 5120
    check_rng = np.random.default_rng(1)
    count = 180 * 1001
    first = (count // 64) * 1024 + count % 64
    assert np.array_equal(check_rng.permutation(2880)[::-1], order[:2880])
    check_rng.integers(1, 8, (first, 2))
    assert np.array_equal(check_rng.permutation(2880)[::-1], order[2880:])
    check_rng.integers(1, 8, (5120000 - first, 2))
    assert check_rng.bit_generator.state == s["rng"]
    np.testing.assert_array_equal(order[s["uid"] :][::-1], s["queue"][0])
    assert all(order[j - 1] == index for index, j in s["cur"])
    assert all(a == 0 and b == 320000 % 1001 for a, b in s["at"])
    data = read(BASE / "20261224_maze_motor/facts.pt")
    dice = np.random.default_rng([1, 1])
    draw = get_asked()
    live = 0
    for uid0, index in enumerate(order[: s["uid"]]):
        g, j = int(index) // 24 + 10, int(index) % 24
        f = data[f"maze-v2:{g}:{j}"]
        n = int((f["teach"] < 6).any(0).sum())
        q, r = draw(f["touched"], n, dice.integers(n), dice)
        if uid0 + 1 in s["visits"]:
            v = s["visits"][uid0 + 1]
            np.testing.assert_array_equal(v["goal"], q)
            np.testing.assert_array_equal(v["reward"], r)
            assert v["lives"] == [index]
            live += 1
    assert dice.bit_generator.state == s["dice"] and live == 16
    dump(
        "verified_schedule",
        dict(
            active_visits=live,
            uid=s["uid"],
            at=s["at"][0][1],
            queue=len(s["queue"][0]),
            generator="exact",
            requests="exact",
            frames_per_update=1024,
        ),
    )
    assert not torch.cuda.is_initialized()
    print(
        "World order, future queue, active slots, episode times and goal/reward arrays, both saved NumPy streams match."
    )


if __name__ == "__main__":
    main()
