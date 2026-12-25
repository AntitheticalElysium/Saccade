"""First explanatory example satisfying the outcome contrast. No selection of models from this illustration."""

from .lab import D, S, torch, np, data, write, save, OUT
from .decide import SEEDS, Planner, files
from .panels import CTRL, DIR
import jax
import sys


@torch.no_grad()
def run():
    z = data("dev_scores")
    i = 240
    e, t, group = z["rows"][i]
    assert group == 0 and e == 40 and t == 48
    view = int(z["visible"][:, i].mean(0).argmax())
    plan = int(z["address"][:, i].mean(0).argmax())
    assert (view, plan) == (7, 3)
    L = np.load(S.LABELS / "s0_dev_labels.npz")
    epi = S.episodes(L)[e]
    start = np.r_[0, (L["ep_T"].astype(int) + 1).cumsum()[:-1]][e]
    RP = D.RP
    _, _, _, step, render = RP.env_and_render()
    initial = RP.advance_to(epi.shard, epi.slot, t)
    record = np.asarray(D.frames_of(epi, 0, t))
    np.testing.assert_array_equal(render(initial), record[-1])
    fields = None
    for f in files("dev"):
        with np.load(f) as fe:
            if i in fe["index"]:
                idx = np.where(fe["index"] == i)[0]
                fields = {k: torch.tensor(fe[k][idx]) for k in fe if not k.startswith("local") and k != "err"}
                break
    assert fields is not None
    models = []
    for s in SEEDS:
        net = Planner("address")
        net.load_state_dict(
            torch.load(OUT / f"fit_address_{s}.pt", map_location="cpu", weights_only=True)["state"]
        )
        models.append(net.eval())

    def score(x):
        v = np.stack([m(x, torch.tensor([0]))[0, :, 0].numpy() for m in models])
        return dict(scores=v.mean(0), choices=v.argmax(1), best=int(v.mean(0).argmax()))

    alt = fields["target"].clone()
    assert fields["match"][0, [view, plan], 1].all()
    alt[0, [view, plan], 1] = alt[0, [plan, view], 1]
    y = score(fields)
    np.testing.assert_allclose(y["scores"], z["address"][:, i].mean(0), atol=2.0e-5)
    info = dict(
        episode=e,
        time=t,
        index=i,
        visible=view,
        address=plan,
        base=y,
        exchange=score({**fields, "target": alt}),
    )
    img = dict(now=record[-1])
    ks = jax.random.split(jax.random.PRNGKey(31561 + i), 16 * 5).reshape(16, 5, 2)
    for name, j in [("onward", plan), ("baseline", view)]:
        pos = np.asarray(initial.player_position)
        delta = DIR[CTRL[j, :4]]
        destination = pos + delta.sum(0) + delta[-1]
        age = z["ages"][i, j]
        then = t - age
        where = destination - L["s_pos"][start + then] + [3, 4]
        old = L["s_view"][start + then][tuple(where)]
        assert old == initial.map[tuple(destination)]
        img[name + "_past"] = record[then]
        img[name + "_slot"] = where
        state = initial
        points = []
        rew = []
        for a, key in zip(CTRL[j], ks[0]):
            _, state, rw, _, _ = step(key, state, int(a))
            rew.append(float(rw))
            points.append(np.asarray(state.player_position))
        gains = np.flatnonzero(np.asarray(state.achievements) & ~np.asarray(initial.achievements))
        np.testing.assert_array_equal(np.diff(np.array([pos, *points]), axis=0)[:4], delta)
        img[name] = np.asarray(render(state))
        info[name] = dict(
            plan=CTRL[j],
            ago=age,
            old=old,
            where=where,
            endpoint=destination,
            positions=points,
            bonus=gains,
            r=rew,
            discounted=z["total"][i, j],
            active_sight=fields["match"][0, j].numpy(),
        )
    print(info)
    save("frames", **img)
    write("example", info)


def plot():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    from .lab import read

    d = data("frames")
    record = read(OUT.parent / "example.json")
    assert record["onward"]["bonus"] == [4] and record["baseline"]["bonus"] == []
    fg = "#133148"
    accent = "#08776c"
    other = "#a65024"
    grey = "#4a6476"
    f = plt.figure(figsize=(14, 5.15), facecolor="white")
    f.text(
        0.034, 0.90, "An earlier sighting changes the route to water", fontsize=20, weight="bold", color=fg
    )
    f.text(
        0.034,
        0.833,
        "Craftax Classic   /   DEV game 40   /   One selected example   /   Real simulator frames",
        color=grey,
        fontsize=11,
    )
    for j, (key, header, subtitle, col) in enumerate(
        [
            ("onward_past", "31 steps earlier", "Water at the left edge", accent),
            ("now", "At the decision", "Both destinations offscreen", fg),
            ("baseline", "Visible route only", "Right, down ×3, interact    +0", other),
            ("onward", "Prospective retrieval", "Down ×4, interact    +1", accent),
        ]
    ):
        x = 0.034 + j * 0.247
        ax = f.add_axes([x, 0.16, 0.21, 0.57])
        ax.imshow(d[key], interpolation="nearest")
        ax.set_axis_off()
        if j == 0:
            r, c = d["onward_slot"]
            ax.add_patch(
                Rectangle(
                    (7 * c - 0.48, 7 * r - 0.48), 7, 7, fill=False, lw=2.4, edgecolor="#fff669", clip_on=False
                )
            )
        f.text(x + 0.105, 0.755, header, ha="center", weight="bold", color=col, fontsize=12)
        f.text(x + 0.105, 0.10, subtitle, ha="center", color=col, fontsize=10.7)
    f.text(
        0.034,
        0.02,
        "The two routes use the same game state and random events. All 16 paired tapes agreed on the reward difference.",
        color=grey,
        fontsize=10.3,
    )
    f.savefig(OUT.parent / "example.png", dpi=130)


if __name__ == "__main__":
    plot() if "--plot" in sys.argv else run()
