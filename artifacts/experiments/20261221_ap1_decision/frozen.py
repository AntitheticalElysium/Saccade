"""Frozen forecast interventions. No imitation or updates. Use archived DEV command IDs."""

from pathlib import Path
import numpy as np, sys, torch, json
from importlib import import_module

here = Path(__file__).resolve().parent
p = here.parent
sys.path.insert(0, str(p / "20261220_aw1_campaign"))
import analysis as A

old = import_module("artifacts.experiments.20261217_memory_in_action.motor")
G = p / "20261217_memory_in_action/run"


def arr(name):
    return np.load(G / ("dev_actor_" + name + ".npy"), mmap_mode="c")


def ref():
    z = A.gather("samples_motors")
    data = np.load(p.parent / "eda/s0/s0_dev_labels.npz")
    index = {j: i for i, j in enumerate(z["rows"])}
    r = np.array([index.get(i, -1) for i in arr("ep")])
    t = arr("t").astype(int)
    take = (r >= 0) & (t < 256) & arr("expert")[:, 0]
    pick = np.flatnonzero(take)
    n = r[take]
    t = t[take]
    y = arr("act")[take, 0].astype(int)
    e = z["rows"][n]
    off = np.r_[0, (data["ep_T"] + 1).cumsum()[:-1]]
    idx = off[e] + t
    np.testing.assert_array_equal(data["t_action"][idx - e], y)
    np.testing.assert_array_equal(z["label"][n, t, 0], y)
    assert z["mask"][n, t, 0].all()
    for k in range(1, 9):
        truth = data["t_action"][idx - e - k]
        np.testing.assert_array_equal(np.where(t >= k, truth, -1), arr("past")[pick, -k])
    assert len(n) == 11907
    new = z["score"][n, t, z["names"].tolist().index("revise")].astype(float)
    return z, n, t, pick, e, y, idx, new, data


def state(d, idx):
    table = d["s_view"][idx, 2:5, 3:6] == 11
    table[:, 1, 1] = False
    table = table.any((1, 2))
    x = d["s_inv"][idx]
    asleep = d["s_sleep"][idx].astype(bool)
    enough = x[:, 0] > 0
    unlocked = d["s_ach"][idx, 5].astype(bool)
    return table, enough, asleep, unlocked


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    z, n, t, pick, e, y, idx, new, data = ref()
    table, wood, sleep, have = state(data, idx)
    probs = {"revise": new}
    actors = {}
    for kind in ("sight", "sight:aux", "sight:goal"):
        q = np.load(G / ("motor_test_" + kind + ".npz"))["p_full"][:, pick].astype(float)
        np.testing.assert_allclose(q.sum(-1), 1.0, atol=5.0e-6)
        suffix = kind.split(":")[-1]
        probs[suffix] = q.mean(0)
        probs[suffix + "_first"] = q[0]
    nets = [old.rebuild("sight:goal", i, torch.device("cpu")) for i in [7731, 7732, 7733]]
    fields = (
        {k: torch.from_numpy(arr(k)[pick]) for k in old.MAIN}
        if hasattr(old, "MAIN")
        else {k: torch.from_numpy(arr(k)[pick]) for k in ["p", "v", "g", "fix", "b", "past", "rec"]}
    )
    ix = torch.arange(len(n))

    def predict(inputs):
        pred = []
        for q in nets:
            out = torch.cat([q(inputs, i)[0][:, 0].softmax(-1) for i in ix.split(256)])
            pred.append(out.numpy())
        return np.mean(pred, axis=0)

    check = predict(fields)
    err = np.abs(check - probs["goal"]).max()
    print("max difference", err, flush=True)
    assert err < 0.002
    # Permute history between games in coarse time bands. Match the previous command and pad outside life.
    h = fields["past"]
    c = np.minimum(t // 16, 8)
    gen = np.random.default_rng(981113)

    def shuffle(keys):
        other = np.arange(len(n))
        for i in np.unique(keys):
            take = np.flatnonzero(keys == i)
            perm = take[np.argsort(e[take], kind="stable")]
            other[perm] = np.roll(perm, len(perm) // 2)
        return torch.as_tensor(other, dtype=torch.long)

    r = shuffle(c)
    s = shuffle((np.minimum(t, 8) * 100 + c) * 20 + h[:, -1].numpy())
    assert torch.equal(h[s, -1], h[:, -1])
    print("shared prev", float(np.mean(e[s.numpy()] == e)), flush=True)
    for name, keys, perm in [
        ("older_commands", ["past"], s),
        ("all_commands", ["past"], r),
        ("record", ["rec"], s),
        ("belief", ["b"], s),
        ("periphery", ["p", "v"], s),
        ("glimpse", ["g", "fix"], s),
    ]:
        d = dict(fields)
        for k in keys:
            d[k] = fields[k][perm]
        probs[name] = predict(d)
        print(name, flush=True)
    for q in nets:
        q.mode = "aux"
    probs["turn_off"] = predict(fields)
    np.savez_compressed(here / "run/decision.npz", ix=pick, **probs)
    comp = [
        ("goal", "revise"),
        ("goal_first", "revise"),
        ("sight_first", "revise"),
        ("goal", "sight"),
        ("goal", "aux"),
    ] + [
        ("goal", k)
        for k in ("turn_off", "all_commands", "older_commands", "record", "belief", "periphery", "glimpse")
    ]
    eligible = table & wood & ~sleep & ~have
    unable = (~table) & wood & ~sleep & ~have
    table_no_wood = table & ~wood & ~sleep & ~have
    grades = {}
    for name, x in probs.items():
        g = {}

        def measure(k, v, m=True):
            use = np.ones(len(n), bool) & m
            g[k] = np.c_[
                np.bincount(n[use], weights=v[use], minlength=320), np.bincount(n[use], minlength=320)
            ]

        a = x.argmax(1)
        ll = np.log(x[np.arange(len(y)), y].clip(1.0e-35))
        for label, mask in {
            "total": True,
            "move": (y >= 1) & (y <= 4),
            "interact": y == 5,
            "awake": ~sleep,
            "asleep": sleep,
            "craft": y >= 11,
            "place": (y >= 7) & (y <= 10),
            "firstpick": (y == 11) & ~have,
            "able": eligible,
            "missing_table": unable,
            "missing_wood": table_no_wood,
            "able_after": eligible & (h[:, -1].numpy() == 8),
            "able_later": eligible & (h[:, -1].numpy() != 8),
        }.items():
            measure("nll_" + label, -ll, mask)
            measure("hit_" + label, a == y, mask)
            measure("wood_" + label, x[:, 11], mask)
            measure("craft_" + label, x[:, 11:].sum(1), mask)
            measure("true_" + label, y == 11, mask)
            measure("risk_" + label, -ll * (np.ones(len(n), bool) & mask))
        grades[name] = g
    A.ROOT = here
    A.judge(grades, comp, "frozen", z["rows"])
    A.save(
        "alignment",
        dict(
            rows=len(n),
            episodes=len(set(e)),
            maxdiff=err.item(),
            unchanged_history_fraction=(e[s.numpy()] == e).mean().item(),
        ),
    )


if __name__ == "__main__":
    run()
