"""The judge is judged first (PLAN.md, 3): answers we understand, made from the pictures and the simulator without any model.

    python test_judge.py PANEL.npz [RAW_DIR [UNTRAINED.npz]]     # RAW_DIR: the drawn forks' pictures; UNTRAINED: an untrained model's answers
Prints every verdict; fails on a wrong one.
"""
import sys
from pathlib import Path

import numpy as np

import judge as J

p = J.load(sys.argv[1])
rng, n = np.random.default_rng(0), len(p["cell_maze"])
today, before, late = (p[f"cell_{k}"].astype(np.float32) / 255 for k in ("today", "before", "late"))
has_old, has_late = p["cell_before"][:, 0, 0] >= 0, p["cell_late"][:, 0, 0] >= 0
wrong = []


def expect(name, got, want, more=""):
    ok = got in want if isinstance(want, tuple) else got == want
    print(f"{'ok   ' if ok else 'WRONG'} {name:72s} {str(got):8s} {more}")
    if not ok:
        wrong.append(name)


# Average contents: the mean colours of a screen cell over the other half of the mazes. Another maze's: what its pair remembers at the same cell and rank.
half, average = p["cell_maze"] // 2 % 2, np.empty_like(today)
for h in (0, 1):
    for c in range(81):
        average[(half == h) & (p["cell_cell"] == c)] = today[(half != h) & (p["cell_cell"] == c)].mean(0)
frames = n // 81
per = frames // len(p["mazes"])
assert (p["cell_maze"].reshape(-1, per * 81) == np.arange(len(p["mazes"]))[:, None]).all()
partner = (np.arange(n).reshape(-1, per * 81)[np.arange(len(p["mazes"])) ^ 1]).ravel()
pick = lambda ok, a, b: np.where(ok[:, None, None], a, b)
full = pick(has_late, late, pick(has_old, before, average))              # what a perfect copier would bring back
near = pick(has_late, late, average)                                     # the same, but blind beyond 64 steps
kind = np.stack([today[(p["cell_kind"] == k)].mean(0) if (p["cell_kind"] == k).any() else today.mean(0) for k in range(4)])[p["cell_kind"]]
error = lambda own, none, avg, other: np.stack([((q - today) ** 2).mean((1, 2)) for q in (own, none, avg, other)], 1)
verdict = lambda e: J.recall(p, e)
noise = lambda s: rng.normal(0, s, today.shape).astype(np.float32)

r = verdict(error(full, average, average, full[partner]))
expect("copies the surface from its most similar old view", r["verdict"], "gain", str([r["long returns"][f"saved against {a}"]["all"] for a in J.ARMS[1:]]))
for k in ("long returns", "long returns, seen from a similar direction", "long returns, from other directions only", "long returns, objects", "long returns, walls",
          "long returns, floor", "out of view for 9 to 64 steps", "in view within 8 steps", "never in view"):
    if k in r:
        print(f"        {k:48s} {r[k]['cells']:7d} cells, error {r[k]['error with its own']:.4f}, saved against the average {r[k]['saved against average contents']['all'][0]:+.4f}")
r = verdict(error(near + noise(.02), average + noise(.02), average + noise(.02), near[partner] + noise(.02)))
expect("sees only the last 64 steps", r["verdict"], ("unclear", "harm"), f"though it saves {r['out of view for 9 to 64 steps']['saved against average contents']['all'][0]:+.4f} on 9 to 64")
r = verdict(error(kind, average, average, kind))
expect("knows that something was there, not what", r["verdict"], "unclear", f"though it saves {r['long returns']['saved against average contents']['all'][0]:+.4f} against the average")
better = average + 0.3 * (today - average)
r = verdict(error(better, average, better, better))
expect("better with any contents", r["verdict"], "unclear", f"though it saves {r['long returns']['saved against none']['all'][0]:+.4f} against none")
r = verdict(error(np.where((p["cell_label"] == J.RETURN)[:, None, None], full, average + noise(.1)), average, average, full[partner]))
expect("recalls old places, but spoils what was in view", r["verdict"], "harm")
r = verdict(error(full[partner], average, average, full))
expect("brings back the wrong maze", r["verdict"], "harm")

back, near_view = p["cell_label"] == J.RETURN, p["cell_angle"] < J.SIMILAR
flat = np.ones((n, 4)) + rng.normal(0, .05, (n, 4))                       # Codex's two (20261223_ap15_review/maze.py), under noise
off, familiar = flat.copy(), flat.copy()
off[back] += [0, -.1, .1, .1]
familiar[back & near_view, 0] -= .4
familiar[back & ~near_view, 0] += .2
expect("beats other contents, but no memory at all is better", verdict(off)["verdict"], "harm")
r = verdict(familiar)
expect("good on familiar views, 20% worse from other directions", r["verdict"], "harm", f"from other directions: {r['from other directions']}")
r = verdict(error(full, average, average, full[partner]))
print(f"        the perfect copier, from other directions only: {r['from other directions']}")
turned = np.where((back & ~near_view)[:, None, None], average + .5 * (today - average), full)
r = verdict(error(turned, average, average, full[partner]))
expect("a copier that also adapts what it recalls", (r["verdict"], r["from other directions"]), (("gain", "gain"),))

for f in (.01, .02, .03, .05, .1, .2, .4):                                   # the smallest real gain it can see: a diluted copy, under a model's own noise
    r = verdict(error(average + f * (full - average) + noise(.1), average + noise(.1), average + noise(.1), average + f * (full[partner] - average) + noise(.1)))
    s = r["long returns"]["saved against average contents"]["all"]
    if f in (.01, .1, .2, .4):
        expect(f"a copy at {100 * f:.0f}% strength", r["verdict"], "unclear" if f == .01 else "gain")
    print(f"        a copy at {100 * f:3.0f}% strength: {r['verdict']:8s} saves {100 * s[0] / r['long returns']['error with its own']:5.1f}% of the error")
base, flagged, trials = error(average + noise(.1), average + noise(.1), average + noise(.1), average + noise(.1)), 0, 300
for i in range(trials):                                                  # no real difference: the arms' names shuffled within each pair of mazes
    order = np.argsort(rng.random((len(p["mazes"]) // 2, 4)), 1)[p["cell_maze"] // 2]
    e = np.take_along_axis(base, order, 1)
    m = p["cell_label"] == J.RETURN
    a = [J.interval(e[m, q] - e[m, 0], p["cell_maze"][m], p["cell_size"][m] == 15, 1000) for q in (2, 3)]
    flagged += all(v[1] > 0 for v in a)
expect("no difference at all, over 300 shuffles", f"{100 * flagged / trials:.1f}%", tuple(f"{100 * q / trials:.1f}%" for q in range(16)), "called a gain (at most 5%)")

true, free, rec = p["move_motion"], p["move_motion_no_walls"], p["move_recorded"]
k, jitter = np.arange(len(true)), lambda s: rng.normal(0, s, true.shape)
r = J.move(p, true + jitter(.02), true + jitter(.02))
expect("knows walls, to 2 cm", (r["knows walls"], r["follows commands"], r["the prompt moves the body"]), (True, True, False) and ((True, True, False),), f"{r['first meetings with a wall']} first meetings; without seeing, {100 * r['without seeing']:.0f}% held back of {100 * r['truly']:.0f}%")
seen = lambda f: free + f * (true - free)
for name, y, want in (("walls ignored, but its exact motion known", free, False), ("the same, to 1 cm", free + jitter(.01), False), ("always expects to be slowed by 10%", free * [.9, .9, 1], False),
                      ("knows only its own motion", p["move_blind"], False), ("sees walls at 10% strength, to 2 cm", seen(.1) + jitter(.02), None), ("at 20%", seen(.2) + jitter(.02), None), ("at 40%", seen(.4) + jitter(.02), None)):
    r = J.move(p, y)
    more = f"{100 * r['beyond what blindness gives']['all'][0]:+.1f}% of the motion {[round(100 * v, 1) for v in r['beyond what blindness gives']['all'][1:]]}"
    expect(name, r["knows walls"], (True, False) if want is None else want, more)
for name, y in (("the recorded motion, whatever the command", np.broadcast_to(true[k, rec][:, None], true.shape)), ("one average motion for every command", np.broadcast_to(true.mean((0, 1)), true.shape)),
                ("the average over the six commands, from this very state", np.broadcast_to(true.mean(1, keepdims=True), true.shape))):
    r = J.move(p, y)
    expect(name, r["follows commands"], False, f"own motion nearest for {r['commands whose own motion is nearest, %']:.0f}%")
expect("the prompt moves the body", J.move(p, true + jitter(.02), true + jitter(.03))["the prompt moves the body"], True)

touched, objects = p["count_touched"], p["count_objects"]
hit, prompt = touched >= 0, np.arange(6) == touched[:, None]
for name, y, want in (("rewards the prompted object", np.where(prompt, .9, .02), True), ("rewards any object touched", np.where(hit[:, None], 1 / objects[:, None], .001) * np.ones(6), False),
                      ("rewards any object touched, surely", np.where(hit[:, None], .95, .001) * np.ones(6), False), ("never expects a reward", np.full((len(touched), 6), .001), False)):
    r = J.count(p, np.where(np.arange(6) < objects[:, None], y, np.nan))
    expect(name, r["follows the prompt"], want, f"{r['touches']} touches")

if len(sys.argv) > 2:
    d = {"the true pictures": [], "the present picture, whatever the command": []}
    for i, (g, j) in enumerate(p["mazes"]):
        raw = np.load(Path(sys.argv[2]) / f"raw-{g:05d}.npz")
        after, now = raw[f"{j}_fork_drawn_image"][..., :3].astype(np.float32), raw[f"{j}_image"][p["draw_t"][p["draw_maze"] == i], None, :, :, :3].astype(np.float32)
        now = np.broadcast_to(now, after.shape)
        for name, q in (("the true pictures", after + rng.normal(0, 8, after.shape)), ("the present picture, whatever the command", now)):
            d[name].append(np.stack([[((a - b) ** 2).mean((-1, -2, -3)) for b in after.swapaxes(0, 1)] for a in np.swapaxes(q, 0, 1)]).transpose(2, 0, 1))
    for name, want in (("the true pictures", True), ("the present picture, whatever the command", False)):
        r = J.draw(p, np.concatenate(d[name]).astype(np.float64))
        expect(name, r["pictures follow commands"], want, f"own picture nearest for {r['commands whose own picture is nearest, %']:.0f}%")
if len(sys.argv) > 3:
    r = J.grade(p, dict(np.load(sys.argv[3])))
    expect("an untrained model: memory", r["recall"]["verdict"], "unclear", f"from pure noise: {r['recall_drawn']['verdict']}")
    expect("an untrained model: walls, commands, pictures, prompt", (r["move"]["knows walls"], r["move"]["follows commands"], r["draw"]["pictures follow commands"], r["count"]["follows the prompt"]), (False,) * 4 and ((False,) * 4,),
           f"own motion nearest for {r['move']['commands whose own motion is nearest, %']:.0f}%, own picture for {r['draw']['commands whose own picture is nearest, %']:.0f}%")
sys.exit(f"WRONG: {wrong}" if wrong else 0)
