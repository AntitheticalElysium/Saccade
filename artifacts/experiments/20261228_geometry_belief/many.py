"""How many older views can be jointly represented with a 24-component cue?"""

import numpy as np, torch
import sys, json, time
import binding as B
from binding import E, ROOT, DECK, ORDER
import carrier as C
from survey import turn
from variants import replacement
import cohort
from overlap import update

COUNT = [1, 2, 4, 8, 16]


def census():
    search = replacement(cohort.course, [("    chosen = []", "    return mid, candidates, table")])
    records = []
    for g in E.DEV:
        data = E.sensor(g)
        for j in range(24):
            rng = np.random.default_rng([5609, g, j])
            pose = data["pose"][j]
            t, c, table = search(pose, data["correct"][j], j, rng)
            for u, row in zip(t, table):
                times = rng.permutation(c[row >= 5])[:16]
                if len(times) >= 2:
                    records.append([g, j, u, len(times), *times, *([-1] * (16 - len(times)))])
    return np.array(records)


def make(raw, minimum):
    rows = raw[raw[:, 3] >= minimum]
    book = torch.load(DECK / "cues.pt", weights_only=True, map_location="cpu")["code"]
    output = {}
    groups = []
    k = minimum
    for g in E.DEV:
        z = rows[rows[:, 0] == g]
        if len(z) == 0:
            continue
        data = E.sensor(g)
        j, t = z[:, 1:3].T
        s = z[:, 4 : 4 + k]
        here = data["pose"][j, t]
        there = data["pose"][j[:, None], s]
        cue = book[ORDER.index(g), j[:, None], s // 8].numpy()
        pose = turn(-here[:, None, 2], there[..., :2] - here[:, None, :2])
        angle = there[..., 2] - here[:, None, 2]
        noise = np.stack(
            [
                np.random.default_rng([2143, int(g), int(a), int(u)]).standard_normal((k, 2)) * 0.5
                for a, u in zip(j, t)
            ]
        ).astype("float32")
        tmp = dict(
            j=j.repeat(k // 2),
            t=t.repeat(k // 2),
            s=s.reshape(-1, 2),
            relation=pose.reshape(-1, 2, 2),
            heading=angle.reshape(-1, 2),
        )
        b = noise.reshape(-1, 2, 2)
        feats = np.concatenate(
            [
                E.compare(data, E.subset(tmp, slice(i, i + 256)), g, b[i : i + 256], "correct")
                for i in range(0, len(b), 256)
            ]
        )
        groups.append(
            dict(
                t=t,
                id=g * 24 + j,
                cue=cue,
                relation=pose,
                error=noise,
                file=pose + noise,
                features=feats.reshape(len(z), k, -1),
            )
        )
    return {k: torch.from_numpy(np.concatenate([q[k] for q in groups])) for k in groups[0]}


def tab(data, scores):
    raw = data["error"].numpy()
    truth = data["relation"].numpy()
    n = data["id"].numpy()
    output = {}
    for (method, count), scatter in scores.items():
        x = np.concatenate(scatter, axis=1)
        err = np.linalg.norm(x, axis=-1)
        d = output.setdefault(count, {})
        raw_distance = np.linalg.norm(raw[:, :count], axis=-1)
        same = d[str(method)] = dict(
            error=E.interval(err.mean(0), n),
            gain=E.interval(raw_distance - err.mean(0), n),
            seeds=err.mean((1, 2)).tolist(),
        )
        if count > 1:
            a, b = np.triu_indices(count, 1)
            est = truth[:, :count][None] + x
            actual = np.linalg.norm(truth[:, a] - truth[:, b], axis=-1)
            predicted = np.linalg.norm(est[:, :, a] - est[:, :, b], axis=-1)
            same["separation"] = E.interval(np.abs(predicted - actual).mean(0), n)
    return output


@torch.no_grad()
def run():
    net, _, meta = B.network(2)
    deck = B.Context(net.belief.mixers[-1], E.DEV)
    start = time.monotonic()
    rows = census()
    print("availability", np.bincount(rows[:, 3]), flush=True)
    doc = {}
    for m in (8, 16, 4, 2):
        ok = rows[:, 3] >= m
        worlds = len(np.unique(rows[ok, 0] * 24 + rows[ok, 1]))
        if worlds < 8:
            continue
        d = make(rows, m)
        fields = {}
        messages = {}
        for seed in E.SEEDS:
            messages[seed] = E.guess(
                d, torch.load(E.files("correct", seed), weights_only=True, map_location="cpu")
            )
            for mode in ("conditional", "direct"):
                field = C.fetch(mode, "delta", seed)[0]
                fields[mode, seed] = field, field.basis()
        scores = {}
        for ids in torch.arange(len(d["t"])).split(48):
            x, st = B.batch(d, ids, deck, 64)
            own = C.transport(net, x, st, [8, 64])
            fade = C.attenuation(net, x).cumsum(1).exp()
            for k in [v for v in COUNT if v <= m]:
                seq = d["cue"][ids, :k]
                pos = d["file"][ids, :k]
                gram = seq @ seq.mT
                dual = torch.linalg.solve(gram + torch.eye(k) * 0.01, seq)
                noise = d["error"][ids, :k]

                def save(key, y):
                    scores.setdefault((key, k), []).append(torch.stack(y).numpy())

                save("file", [noise, noise])
                save("immediate", [noise + messages[v][ids, :k] for v in E.SEEDS])
                for mode in ("conditional", "direct"):
                    for how, keys in [("sum", seq), ("dual", dual)]:
                        record = []
                        for seed in E.SEEDS:
                            field, uv = fields[mode, seed]
                            inc = update(field, uv, st, seq, pos, messages[seed][ids, :k], keys)
                            answer = []
                            for endpoint, h in zip((16, 128), own):
                                z = field.read(h + inc * fade[:, endpoint, :, None, None], seq, uv)
                                answer.append(
                                    (z - d["relation"][ids, :k]) if mode == "direct" else (z + noise)
                                )
                            record.append(answer)
                        for i, delay in enumerate((8, 64)):
                            save(f"{mode}_{how}_{delay}", [q[i] for q in record])
        out = tab(d, scores)
        doc[m] = dict(episodes=worlds, events=int(ok.sum()), result=out)
        for k, dn in out.items():
            print(
                m,
                k,
                *[
                    round(dn[tag]["error"][0], 4)
                    for tag in (
                        "file",
                        "immediate",
                        "direct_sum_8",
                        "direct_dual_8",
                        "conditional_dual_8",
                        "direct_dual_64",
                    )
                ],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    (ROOT / "capacity.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    run()
