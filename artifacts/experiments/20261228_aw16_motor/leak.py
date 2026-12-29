"""Does the recorded walk still give the answer away, once the instruction is drawn again? On 600 recorded training mazes: how often the teacher's word is simply what the game's own player did next, or had just
done; under the recorded instruction, and under one drawn again (lessons.py). No model.

    CUDA_VISIBLE_DEVICES= MAMBA_DETERMINISTIC=1 SPEED_WORLD=maze nice ../../../.venv/bin/python leak.py        # half a minute
"""
from aw16 import D, np, settings
from lessons import LOST, asked, facts

dice, rows = np.random.default_rng(0), {"as recorded": [], "drawn again": []}
for ep in D.load_split(settings())["train"][::5][:600]:
    f, a = {k: v.numpy() for k, v in facts()[ep.key].items()}, D.episode_fields(ep)["actions_taken"].numpy()
    t, things = np.arange(ep.T), int((f["teach"] < LOST).any(0).sum())
    for name, goal in (("as recorded", f["goal"].astype(int)), ("drawn again", asked(f["touched"], things, dice.integers(things), dice)[0])):
        g = goal[:-1]
        rows[name].append(np.stack([f["teach"][t, g], a, np.r_[LOST, a[:-1]], f["noticed"][t, g], f["shown"][t, g]], 1))
for name, r in rows.items():
    teach, did, last, noticed, shown = np.concatenate(r).astype(int).T
    print(f"\ninstruction {name}: the teacher's word is ...            what the player did next   what he had just done   the commonest word")
    for what, on in (("in view", shown > 0), ("must be remembered", (noticed > 0) & (shown == 0)), ("never noticed", noticed == 0)):
        on = on & (teach < LOST)
        print(f"  the thing {what:20s} {on.sum():7d} moments {100 * (teach == did)[on].mean():18.0f}% {100 * (teach == last)[on].mean():22.0f}% {100 * np.bincount(teach[on]).max() / on.sum():18.0f}%")
