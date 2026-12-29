"""Infer what AW1.6's fixed scorer asks. No trained actor and no simulator interaction."""

from pathlib import Path
import sys, json, time, os
import numpy as np
import torch

HOME = Path(__file__).resolve().parent
A = HOME.parent / "20261228_aw16_motor"
sys.path.insert(0, str(A))
from aw16 import D, SP, settings
import examine
import lessons

assert Path(examine.__file__).parent == A
assert not torch.cuda.is_available()
torch.set_num_threads(1)
P = 8
RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"


def average(a):
    return float(np.mean(a)) if len(a) else None


def panel(eps, seed):
    """Duplicate the examiner's public input stream and order, including the last frame."""
    cur = lessons.Lessons(eps, len(eps), P, seed, None, settings()["data"]["corpora"])
    games = [(w, goal, reward) for w, goal, reward in (cur.visits[uid] for _, uid in cur.cur)]
    looks = []
    labels = []
    pay = []
    for at in range(0, 1001, 64):
        c = cur.next(min(64, 1001 - at))
        assert np.array_equal(
            c["ts"][:, P:], np.arange(at, at + c["ts"].shape[1] - P)[None].repeat(len(eps), 0)
        )
        looks.append(c["fixation"][:, P:])
        labels.append(c["teach"][:, P:])
        pay.append(c["reward"][:, P:])
    looks = np.concatenate(looks, 1)
    labels = np.concatenate(labels, 1)
    pay = np.concatenate(pay, 1)
    out = {}
    for i, (w, goal, reward) in enumerate(games):
        ep = eps[w]
        f = cur.known(w)
        t = np.arange(1000)
        teach, known, shown = [f[k][t, goal[:1000]] for k in ("teach", "noticed", "shown")]
        assert np.array_equal(np.where(teach < 6, teach.astype(int), -1), labels[i, :1000]) and labels[i, 1000] == -1
        assert np.array_equal(reward, pay[i])
        lag = np.r_[goal[0], goal[:999]]
        repeats = np.r_[False, goal[1:1000] == goal[:999]]
        act = D.episode_fields(ep)["actions_taken"].numpy()
        out[ep.key] = dict(
            maze=ep.shard * 24 + ep.slot,
            t=t,
            teach=labels[i, :1000],
            noticed=known,
            shown=shown,
            prev=f["teach"][t, lag].astype(int),
            repeat=repeats,
            goal=goal[:1000],
            last=np.r_[6, teach[:999]],
            action=act,
            prior=np.r_[6, act[:999]],
            fix=looks[i, :1000],
            paid=pay[i, :1000],
            lane=i,
            other=eps[games[(i - 1) % len(games)][0]].key,
        )
    return out


def last(mark):
    return np.maximum.accumulate(np.where(mark, np.arange(len(mark))[:, None], -9999), 0)


def support(ep):
    f = D.episode_fields(ep)
    row = lessons.facts()[ep.key]
    G = SP.point(f["geometry"]).numpy()[:-1]
    with np.load(RAW / f"raw-{ep.shard:05d}.npz") as a:
        px = a[f"{ep.slot}_shown_pixels"][:1000]
        cols = a[f"{ep.slot}_colours"]
        centers = a[f"{ep.slot}_objects"]
    assert np.array_equal(cols, row["colours"].numpy()) and np.allclose(centers, row["objects"].numpy())
    n = len(centers)
    visible = px >= 25
    count = last(visible)
    assert np.array_equal(visible, row["shown"][:, :n].numpy() > 0)
    assert np.array_equal(count >= 0, row["noticed"][:, :n].numpy() > 0)
    cover = np.linalg.norm(G[:, :, :3, None] - centers.T, axis=2) < 0.7
    opportunities = np.cumsum(cover.sum(1), 0)
    opportunities = np.concatenate([np.zeros_like(opportunities[:1]), opportunities[:-1]])
    delivery = -np.expm1(5120 * np.log1p(-opportunities / np.maximum(1, np.arange(1000) * 81)[:, None]))
    return px, np.arange(1000)[:, None] - last(px > 0), delivery


def inspect():
    eps = D.load_split(settings())["dev"]
    groups = {}
    for e in eps:
        groups.setdefault(len(lessons.facts()[e.key]["colours"]), []).append(e)
    sessions = [{}, {}]
    for batch in groups.values():
        for j in range(0, len(batch), 8):
            for i in [0, 1]:
                sessions[i].update(panel(batch[j : j + 8], 1 + i))
    assert len(sessions[0]) == len(sessions[1]) == len(eps)
    facts = lessons.facts()
    extra = []
    pairs = []
    opportunities = []
    sharp = []
    for e in eps:
        px, age, delivery = support(e)
        f = facts[e.key]
        a, b = (s[e.key] for s in sessions)
        hidden = []
        for z in (a, b):
            rows = z["t"], z["goal"]
            z.update(visible=px[rows], age=age[rows], supply=delivery[rows])
            hidden.append((z["teach"] >= 0) & (z["noticed"] > 0) & (z["shown"] == 0))
        pair = hidden[0] & hidden[1] & (a["teach"] != b["teach"]) & (a["goal"] != b["goal"])
        if pair.any():
            hist = np.minimum(a["age"], b["age"])
            pairs.append(
                dict(
                    maze=e.key,
                    counts=int(pair.sum()),
                    both65=int((pair & (hist >= 65)).sum()),
                    different_eyes=int(np.sum(pair & (a["fix"] != b["fix"]).any(1))),
                    same_prefix=int(
                        np.sum(pair & ((a["goal"] != b["goal"]).cumsum() == 1) & (a["paid"] == b["paid"]))
                    ),
                )
            )
        # Same previous goal and reward history up to the draw. Keep the two
        # alternatives legal under the original game, including the exclusions.
        n = px.shape[-1]
        time = np.arange(1000)
        actions = f["teach"].numpy()[:, :n]
        paid = np.r_[False, D.episode_fields(e)["rewards"].numpy()[:999] > 0]
        touched = np.r_[0, f["touched"].numpy().astype(int)[:999]]
        missing = f["noticed"].numpy()[:, :n].astype(bool) & (actions < 6) & (px == 0)
        legal = (paid[:, None]) & ((touched[:, None] & (1 << np.arange(n))) == 0)
        for condition, yes in [
            ("history_pair", missing),
            ("legal_new", missing & legal),
            ("legal_old", missing & legal & (age >= 65)),
        ]:
            matches = np.triu(
                (actions[:, :, None] != actions[:, None, :]) & yes[:, :, None] & yes[:, None, :], k=1
            )
            opportunities.append((condition, e.key, int(matches.any((1, 2)).sum()), int(matches.sum())))
        for z, mask in zip((a, b), hidden):
            extra.append(
                np.stack(
                    [
                        np.full(1000, len(px[0])),
                        mask,
                        z["age"],
                        z["visible"],
                        z["repeat"],
                        z["supply"],
                        z["action"] == z["teach"],
                        z["prior"] == z["teach"],
                    ],
                    1,
                )
            )
    result = dict(games=len(eps), by_colors={k: len(v) for k, v in groups.items()})
    p = np.concatenate(extra, 0)
    for group, idx in (
        ("all", p[:, 1] > 0),
        ("small", (p[:, 0] == 3) & (p[:, 1] > 0)),
        ("large", (p[:, 0] == 6) & (p[:, 1] > 0)),
    ):
        x = p[idx]
        result[group] = dict(
            n=len(x),
            partially_in_view=average(x[:, 3] > 0),
            ago65=average(x[:, 2] >= 65),
            repeat_goal=average(x[:, 4]),
            geom_chance=average(x[:, 5]),
            walk=average(x[:, 6]),
            previous=average(x[:, 7]),
        )
    az, bz = ([s[e.key] for e in eps] for s in sessions)
    result["pair"] = dict(
        games=len(pairs),
        **{k: sum(r[k] for r in pairs) for k in pairs[0] if k != "maze"},
        same_lane=sum(a["lane"] == b["lane"] for a, b in zip(az, bz)),
        different_donor=sum(a["other"] != b["other"] for a, b in zip(az, bz)),
    )
    result["opportunities"] = {
        k: dict(
            worlds=sum(a > 0 for w, e, a, b in opportunities if w == k),
            moments=sum(a for w, e, a, b in opportunities if w == k),
            pairs=sum(b for w, e, a, b in opportunities if w == k),
        )
        for k in ("history_pair", "legal_new", "legal_old")
    }
    # Counterexample. The teacher is available for every target. Ask it about the
    # PREVIOUS goal every time instead. This policy cannot respond to a new instruction.
    for rule in ("prev", "last", "prior", "action"):

        def session(rows):
            def stack(k):
                return np.concatenate([np.broadcast_to(z[k], (1000,)) for z in rows])

            which = stack(rule)
            logits = np.eye(6, dtype=np.float32)[np.where(which < 6, which, 0)]
            return {k: stack(k) for k in ("t", "maze", "goal", "teach", "noticed", "shown")} | dict(
                own=logits, other=logits
            )

        doc = examine.table([session(az), session(bz)])
        result[rule] = doc["under both instructions, both hidden, both noticed"]["right"]
        assert result[rule][-1] == result["pair"]["counts"]
    print(json.dumps(result, indent=1), flush=True)
    (HOME / "exam.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    inspect()
