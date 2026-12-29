"""Frozen preregistered 8-step checkpoint selection. Prior returned cells before seeing the target."""

import sys, time, json
from pathlib import Path
import numpy as np
from collections import defaultdict
import torch
import confidence as L
from confidence import BASE, SNAP, MOMENT, SCHEMES
import walk_data as W
from walk_data import RUN, TIMES, E, B, C, DECK, ROOT, SIGNALS, CONDITIONS
import walk
from survey import turn

S = 8


def supplied(g, condition):
    info = walk.study(g, condition)
    with np.load(RUN / f"{condition}-{g}.npz") as f:
        for k in SIGNALS:
            info[k + "_fields"] = f[k + "_fields"]
    return info


def params(model, data, k, idx, when):
    ix = when - TIMES[0]
    sel = data["s"][:, ix]
    loc = data["pose"]
    a = loc[np.arange(len(sel))[:, None, None], sel]
    b = loc[:, when]
    delta = turn(-b[:, :, None, 2], a[..., :2] - b[:, :, None, :2])
    theta = a[..., 2] - b[:, :, None, 2]
    age = np.log1p(when[None, :, None] - sel)
    extra = np.stack([delta[..., 0] / 3, delta[..., 1] / 3, np.sin(theta), np.cos(theta), age / 6], -1)
    signal = torch.from_numpy(data[k][idx][:, ix])
    feat = torch.from_numpy(data[k + "_fields"][:, ix]).float()
    v, r = model.weight(signal, feat, torch.from_numpy(extra).float())
    cue = (
        torch.from_numpy(data["cue"])
        if model.scheme == "visual"
        else model.basis()[None].expand(len(loc), -1, -1)
    )
    return cue, torch.as_tensor(sel), signal, v, r


def update(inc, cue, selected, signal, a, beta, t, native):
    ids = selected[:, t]
    k = cue[torch.arange(len(cue))[:, None], ids][:, None]
    change = (signal[:, t] * a[:, t, :, None] / 0.5)[:, None]
    before = k @ (native + inc).mT
    add = (change - before * beta[:, t, None, :, None]).mT @ k
    return inc + add


def sequence(p, gain, native, step=8, limit=1001):
    cue = p[0]
    n = len(cue)
    top, fade = native
    state = top[:, 0] * 0
    result = torch.empty((n, limit, 2, 24))
    snapshot = {}
    for i in range(limit):
        # Read before the current picture is incorporated.
        result[:, i] = ((top[:, i] + state) * gain).sum(1) * 0.5
        if i >= 129 and (i - 129) % step == 0:
            state = update(state, *p, (i - 129) // step, top[:, i])
        state = state * fade[:, i, :, None, None]
    return result


def static(file):
    with np.load(file) as z:
        return torch.from_numpy(z["projected"][2:].copy()), torch.from_numpy(z["factor"])


@torch.no_grad()
def verify(g=2):
    act, _, _ = B.network(2)
    m = act.belief.mixers[-1]
    record = static(RUN / f"population{g}.npz")
    input = torch.as_tensor(np.load(DECK / f"x_{g}.npy", mmap_mode="r")[0].astype("float32"))[None]
    data = supplied(g, "poor")
    r = {}
    for scheme in SCHEMES:
        seed = E.SEEDS[0]
        model, _ = L.restore(scheme, seed)
        field = W.variant(("delta", seed))
        uv = field.basis()
        p = params(model, data, "estimated", 0, TIMES[::8])
        cue, ids, signal, a, b = p
        gain = model.head.softmax(0).view(1, 4, 1, 1)
        ref = sequence(p, gain, (record[0][0], record[1]))
        # Compare exact 8-step training unroll.
        h = model.learn(
            record[0][0][:, SNAP],
            record[1][:, 129:993].reshape(24, len(MOMENT), 8, 4).prod(2),
            cue[torch.arange(len(cue))[:, None, None], ids[:, :108]],
            signal[:, :108],
            a[:, :108],
            b[:, :108],
        )
        match = (ref[:, SNAP[1:]] - h).abs().max().item()
        state = m.initial(1, "cpu")
        clean = m.initial(1, "cpu")
        diff = []
        effect = []
        issued = []
        for t in range(1001):
            basis = field.population(state.ssm, uv)
            answer = (basis * gain).sum(1) * 0.5
            diff.append(float((answer[0] - ref[0, t]).abs().max()))
            if t >= 129 and (t - 129) % 8 == 0:
                n = (t - 129) // 8
                q = cue[0, ids[0, n]]
                delta = a[0, n, :, None] * signal[0, n] / 0.5 - b[0, n, :, None] * (q @ basis.mT)
                # The literal update, not adding a separate state for the agent.
                write = (uv[0] @ delta.mT) @ (q @ uv[1].mT)
                state = C.change(state, state.ssm + write)
            x = input[:, 2 * t : 2 * t + 2]
            y, state = m(act.belief.norms[-1](x), state)
            v, clean = m(act.belief.norms[-1](x), clean)
            p1, p0 = act.belief.final_norm(x + y), act.belief.final_norm(x + v)
            effect.append(float((p1 - p0).norm() / p0.norm()))
            issued.append(p1[:, -1])
        r[scheme] = dict(
            peak_abs_error=max(diff),
            training_path=match,
            output_change=float(np.mean(effect)),
            peak=max(effect),
        )
        assert max(diff) < 0.0001 and match < 0.0001, r[scheme]
    print(r)
    (ROOT / "confidence_check.json").write_text(json.dumps(r, indent=1) + "\n")


@torch.no_grad()
def evaluate(seeds=E.SEEDS, schemes=SCHEMES):
    rows = W.old_queries()
    start = time.monotonic()
    models = {(method, i): L.restore(method, E.SEEDS[i])[0] for method in schemes for i in range(len(seeds))}
    arm = {}
    diagnostics = {}
    for (method, i), model in models.items():
        _, ck = L.restore(method, E.SEEDS[i])
        diagnostics[method + str(i)] = dict(
            step=ck["step"],
            val=ck["val"],
            weights=model.mix.softmax(0).tolist(),
            period=model.period.exp().tolist(),
            head=model.head.softmax(0).tolist(),
        )
    for condition in CONDITIONS:
        keep = defaultdict(list)
        details = defaultdict(list)
        for g in E.DEV:
            truth = E.sensor(g)
            data = supplied(g, condition)
            proj, fade = static(RUN / f"population{g}.npz")
            for (scheme, i), net in models.items():
                for source in SIGNALS:
                    p = params(net, data, source, i, TIMES[::8])
                    code, _, _, a, b = p
                    latent = sequence(p, net.head.softmax(0).view(1, 4, 1, 1), (proj[i], fade))
                    update = {**data, "cue": code.numpy()}
                    record = walk.measure(g, rows, truth, update, source, 8, latent.numpy())
                    keep[scheme, i, source].append(record)
                    details[scheme, i, source].append([float(a.mean()), float(b.mean())])
            print(condition, g, round(time.monotonic() - start, 2), flush=True)
        blocks = arm[condition] = {}
        for source in SIGNALS:
            for scheme in schemes:
                parts = [keep[scheme, i, source] for i in range(len(seeds))]
                merged = walk.lines(parts) if len(parts) == 2 else parts[0]
                r = walk.report(merged)
                for key, v in r["panel"].items():
                    v.pop("rescued")
                    v.pop("lost")
                r["seeds"] = [
                    dict(
                        gain=sum((a["now"] - a["old"]).sum() for a, b in p) / len(rows),
                        rescued=int(sum((a["now"] > a["old"]).sum() for a, b in p)),
                        lost=int(sum((a["now"] < a["old"]).sum() for a, b in p)),
                        coeff=np.mean(details[scheme, i, source], 0).tolist(),
                    )
                    for i, p in enumerate(parts)
                ]
                common = [keep["shared", i, source] for i in range(len(seeds))]
                avg = walk.lines(common) if len(common) == 2 else common[0]
                maze = np.concatenate([v["maze"] for v, j in merged])
                contrast = np.concatenate([v["now"] - u["now"] for (v, j), (u, z) in zip(merged, avg)])
                r["vs_shared"] = E.interval(contrast, maze)
                print(
                    scheme,
                    source,
                    round(r["panel"]["all"]["net"][0], 5),
                    round(r["support"]["gain"][0], 4),
                    np.round(r["vs_shared"], 5),
                    flush=True,
                )
                blocks[scheme + "-" + source] = r
    (ROOT / ("confidence.json" if len(seeds) == 2 else "run/one_fit.json")).write_text(
        json.dumps(dict(fits=diagnostics, arms=arm), indent=1) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify()
    elif len(sys.argv) > 1:
        evaluate(seeds=E.SEEDS[:1])
    else:
        evaluate()
