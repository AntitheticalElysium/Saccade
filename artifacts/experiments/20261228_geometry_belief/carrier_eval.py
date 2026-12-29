"""Blind interventions at the same old cues. Stored rows stay read-only throughout.
Compute native outputs with the actual modified state, including the frozen reward head.
"""

import time, sys, json
from collections import defaultdict
import numpy as np
import torch

import binding as B
from binding import E, H, Context, ROOT, network
import carrier as C
import assay as A

OUT = C.BASE / "answers"
ARMS = ("conditional-add", "direct-add", "conditional-delta", "direct-delta")


def shifted(m, y, file):
    return y - file if m.mode == "direct" else y


@torch.no_grad()
def score(net, deck, d, panels, arms, reward, full=False):
    delay = 64 if full else 8
    at = list(H) if full else [8]
    rows = defaultdict(list)
    for ids in torch.arange(len(d["t"])).split(40):
        x, st = B.batch(d, ids, deck, delay)
        seq, out = C.transport(net, x, st, at, True)
        history = C.attenuation(net, x).cumsum(1).exp()
        u = history[:, [2 * a for a in at], :, None, None]
        use = at.index(8)
        if full:
            future = torch.stack(
                [
                    reward[g][j, t + 9]
                    for g, j, t in zip(d["g"][ids].tolist(), d["j"][ids].tolist(), d["t"][ids].tolist())
                ]
            )

            def loss(x):
                return -net.outcome.reward_logp(net.outcome.features(x[:, 17], None), future)

            h0 = loss(out)
        cue = d["cue"][ids]
        old = d["file"][ids]
        for tag, m in arms.items():
            uv = m.basis()
            for f, source in enumerate(["correct", "estimated"]):
                z = panels[ids, f]

                def record(key, v):
                    rows[tag, source + "_" + key].append(v.numpy())

                def write(info):
                    return m.increment(st.ssm, cue, old, info, uv)

                inc = write(z)

                def answer(state, signal):
                    return shifted(m, m.read(state, signal, uv), old)

                def response(update):
                    return answer(seq[use] + update * u[:, use], cue)

                for step, end, scale in zip(at, seq, u.unbind(1)):
                    record("delay" + str(step), answer(end + inc * scale, cue))
                if not full:
                    continue
                # Actual modified recurrent state through the ordinary mixer. This path
                # has no access to any clean store, extra reference model or state.
                after = C.change(st, st.ssm + inc)
                active, ob = C.transport(net, x[:, :18], after, [8], True)
                check = answer(active[0], cue)
                difference = (check - response(inc)).abs().max()
                assert difference < 1e-4, difference
                record("literal", check)
                record("swapped", response(write(z.flip(1))))
                record("absent", answer(seq[use], cue))
                record("no_sight", response(write(z * 0)))
                record("first_missing", response(write(z * z.new_tensor([0.0, 1.0])[None, :, None])))
                record("read_swapped", answer(active[0], cue.flip(1)))
                record("delta_norm", A.diff(after.ssm.flatten(1), st.ssm.flatten(1)))
                record("delta_typical", inc.norm(dim=(2, 3)).mean(1))
                record("drift", A.diff(ob[:, 16], out[:, 16]))
                record("drift_pred", A.diff(ob[:, 17], out[:, 17]))
                record("drift_plain", torch.zeros_like(h0))
                record("when_written", A.diff(ob[:, 0], out[:, 0]))
                record("on_pay", future)
                record("after", loss(ob))
                record("parent", h0)
                record("plain", h0)
                record("decay", history[:, 16])
    blank = {}
    for (tag, k), v in rows.items():
        blank.setdefault(tag, {})[k] = np.concatenate(v)
    return blank


def path(tag, case, seed):
    return OUT / f"{tag}-{case}-{seed}.npz"


@torch.no_grad()
def evaluate(seeds, which=ARMS):
    net, _, details = network(2)
    deck = Context(net.belief.mixers[-1], E.DEV)
    reward = {g: torch.from_numpy(A.scores(g)) for g in E.DEV}
    OUT.mkdir(exist_ok=True)
    tic = time.monotonic()
    for seed in seeds:
        arms = {tag: C.fetch(*tag.split("-"), seed)[0] for tag in which}
        for case in ("independent", "clean", "one", "common", "wrong"):
            left = {tag: m for tag, m in arms.items() if not path(tag, case, seed).exists()}
            if not left:
                continue
            d = B.assemble(E.DEV, case, seed)
            keep = d["kind"] == 0
            sub = A.only(d, keep)
            rows = score(net, deck, sub, sub["message"], left, reward, case == "independent")
            if case == "independent":
                miss = A.only(d, ~keep)
                remainder = score(net, deck, miss, miss["message"], left, None)
                for tag in left:
                    for src in ("correct", "estimated"):
                        rows[tag][src + "_weak"] = remainder[tag][src + "_delay8"]
            for tag, result in rows.items():
                dst = path(tag, case, seed)
                with dst.with_suffix(".tmp").open("wb") as s:
                    np.savez(s, **result)
                dst.with_suffix(".tmp").replace(dst)
            print(case, seed, round(time.monotonic() - tic, 2), flush=True)


def joined(tag, case, seeds):
    arrays = defaultdict(list)
    for seed in seeds:
        with np.load(path(tag, case, seed)) as b:
            for k, v in b.items():
                arrays[k].append(v)
    return {k: np.stack(v) for k, v in arrays.items()}


def summary(tags, seeds, name):
    results = {arm: {} for arm in tags}
    for case in ("independent", "clean", "common", "one", "wrong"):
        d = E.load(E.DEV, case, "correct")
        keep = d["kind"] == 0
        sub = A.only(d, keep)
        for arm in tags:
            v = joined(arm, case, seeds)
            for source in ("correct", "estimated"):
                reps = results[arm].setdefault(source, {})
                if case == "independent":
                    keys = [f"delay{h}" for h in H] + [
                        "no_sight",
                        "swapped",
                        "read_swapped",
                        "absent",
                        "first_missing",
                    ]
                    for which in keys:
                        reps[which] = E.metrics(sub, v[source + "_" + which])
                    for i in [1, 2]:
                        reps["weak" + str(i)] = E.metrics(A.only(d, ~keep), v[source + "_weak"], i)
                    tests = reps["tests"] = A.secondary(sub, v, source)
                    tests.update(
                        bound=float(abs(v[source + "_delay8"] - v[source + "_literal"]).max()),
                        rms_write_pcts=np.percentile(v[source + "_delta_norm"], [10, 50, 90, 99]).tolist(),
                        fade=v[source + "_decay"].mean((0, 1)).tolist(),
                    )
                else:
                    reps[case] = E.metrics(sub, v[source + "_delay8"])
    for arm in tags:
        for source, q in results[arm].items():
            print(arm, source, {k: round(v["mean"][0], 3) for k, v in q.items() if k != "tests"}, flush=True)
            print("drift", q["tests"]["belief_shift"][0], "nll", q["tests"]["nll_change"], flush=True)
    (ROOT / name).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        summary(ARMS, E.SEEDS, "carrier.json")
    else:
        evaluate([int(s) for s in sys.argv[1:]])
