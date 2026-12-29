"""One observed alignment cue, two independent axes of disturbance. Frozen geometry and forecast tests."""

from pathlib import Path
import json, sys, time
import numpy as np
from base29 import HERE, RUN, TR, sha, save, torch, GPU
import core29 as C
import read29 as R
import curve29
import evaluate29 as E
import physical29 as P
from sharing29 import check
from score29 import boots, ci, result


def evidence(mode):
    a = json.loads((HERE / "boundary_selection.json").read_text())
    assert a["source"] == sha(HERE / "boundary_data.py") and a["distance"] == 0.25
    x = a[mode]
    assert x["walks"] == 96
    for group, d in x["instruments"].items():
        assert sha(C.RECORDS / f"evidence-{group}-{mode}-28439.pt") == d
    return {(j["g"], j["j"]): j for j in x["records"]}


def observed(item, mode):
    i = item["index"]
    file = RUN / f"boundary/{item['g']}-{item['j']}-{mode}.npz"
    assert sha(file) == item["digest"]
    with np.load(file) as a:
        assert int(a["t"][i]) == item["t"] and int(a["s"][i]) == item["s"]
        assert np.allclose(a["axis"][i], item["axis"])
        return dict(a)


def delta(h, t, s, pose):
    key = P.dates[s] - P.dates[t]
    pre = np.einsum("nij,nj->ni", h[t], key)
    after = np.einsum("nij,nj->ni", h[t + 1], key)
    return np.stack([P.turn(-pose[t, 2], x) for x in (pre, after)], 1)


def passive(h, path, ref, b):
    t, s, axes = b["t"], b["s"], b["axis"]

    def offset(p):
        return P.turn(-p[t, 2], p[s, :2] - p[t, :2])

    error = offset(path) - offset(ref)
    before_after = error[:, None] + delta(h, t, s, path)
    components = np.einsum("nka,nta->ntk", axes, before_after)
    return np.abs(components)


def cpu_scores(config, arm, mode):
    selected = evidence(mode)
    values = []
    checkpoints = set()
    block = RUN / "evaluation-dev" / (Path(config).stem + "-" + arm)
    for key in E.cases("dev"):
        g, j = key
        entry = selected[key]
        raw = observed(entry, mode)
        with np.load(block / f"{mode}-{g}-{j}.npz") as x:
            checkpoints.add(json.loads(str(x["header"]))["checkpoint"])
            sig = passive(x["field_full"], x["pose"].astype(float), P.raw(g)[0][j], raw)
            values.append(np.stack([np.full((2, 2), len(sig)), sig.sum(0)], axis=-1))
    assert len(checkpoints) == 1
    t = np.array(values)
    scores = {k: result(q[:, 1], q[:, 0]) for k, q in zip(["across", "along"], t.transpose(2, 0, 1, 3))}
    scores.update(checkpoint=checkpoints.pop(), opportunities=sum(x["count"] for x in selected.values()))
    assert scores["opportunities"] == scores["across"]["cases"]
    return scores


@torch.no_grad()
def evaluate(model, head, arm, infos, mode, ref=None):
    # Always use a pair in the original numerical order. No interaction between streams.
    n = len(infos)
    assert n == 2
    games = [(i["g"], i["j"], mode, 28439) for i in infos]
    change = torch.from_numpy(np.stack([observed(i, mode)["observations"] for i in infos])).to(C.DEV)
    times = torch.tensor([x["t"] for x in infos], device=C.DEV)
    dates = torch.tensor([x["s"] for x in infos], device=C.DEV)
    idx = torch.arange(n, device=C.DEV)
    slot = torch.tensor([x["slot"] for x in infos], device=C.DEV)
    axes = torch.tensor([x["axis"] for x in infos], device=C.DEV, dtype=torch.float32)
    key = C.B.clock(dates) - C.B.clock(times)
    length = min(1001, 64 * ((int(times.max()) + 65) // 64))
    assert length > int(times.max()) + 1
    data = C.block(games, total=length)
    obs = data[1]
    assert torch.equal(obs["selected"][idx, times, slot], dates)
    src = obs["pairs"].clone()
    phi = obs["pose"][idx, times, 2]

    def compare(x):
        v = (x @ key[:, :, None]).squeeze(-1)
        return (axes @ C.B.rot(v, -phi)[:, :, None]).squeeze(-1)

    responses = []
    gap = 0
    baseline = curve29.without_drawing(model, head, arm, data)
    if ref is not None:
        for j, v in enumerate(ref):
            with np.load(v) as f:
                earlier = torch.as_tensor(f["field_full"][:length], device=C.DEV)
                gap = max(gap, float((baseline["field"][j] - earlier).abs().max()))
        assert gap < 1.0e-5, gap

    for dose in range(-1, 4):
        check()
        if dose < 0:
            h = baseline
        else:
            obs["pairs"] = src.clone()
            obs["pairs"][idx, times, slot, :84] = change[:, dose]
            h = curve29.without_drawing(model, head, arm, data)
        mask = torch.arange(length, device=C.DEV)[None, :] < times[:, None]
        earlier = (h["posterior"][mask].float() - baseline["posterior"][mask].float()).abs().max()
        same = (h["field"][idx, times] - baseline["field"][idx, times]).abs().max()
        assert max(float(earlier), float(same)) < 1.0e-5
        fixed, _ = R.recovered(head, arm, data, baseline, "full")
        direct = compare(h["field"][idx, times + 1])
        held = compare(fixed[idx, times + 1])
        rn = h["noise"][idx, times]
        if dose < 0 or arm.mode == "local":
            assert float((direct - held).abs().max()) < 1.0e-5
        if arm.mode == "direct":
            assert torch.equal(held, compare(baseline["field"][idx, times + 1]))
        responses.append(
            torch.cat([direct, held, rn[:, None], earlier.expand(n, 1), same.expand(n, 1)], -1)
        )
    obs["pairs"] = src
    return torch.stack(responses, 1).cpu().numpy(), gap


def run(config, agent, mode):
    if GPU:
        TR.pin_kernels()
    inputs = evidence(mode)
    model, head, arm, digest = E.opened(config, agent)
    tag = Path(config).stem + "-" + agent
    out = RUN / f"perturb-{tag}"
    out.mkdir(exist_ok=True)
    seq = E.cases("dev")
    tic = time.monotonic()
    for ix in range(0, len(seq), 2):
        check()
        file = out / f"{mode}-{ix}.npz"
        keys = seq[ix : ix + 2]
        cases = [inputs[k] for k in keys]
        ref = [RUN / "evaluation-dev" / tag / f"{mode}-{g}-{j}.npz" for g, j in keys]
        sig = json.dumps(
            dict(
                code=sha(__file__),
                clock=sha(HERE / "curve29.py"),
                test=sha(HERE / "boundary_selection.json"),
                source=E.source(),
                inputs=keys,
                model=digest,
                raw=[sha(f) for f in ref],
            ),
            sort_keys=True,
        )
        if file.exists():
            with np.load(file) as z:
                assert str(z["sig"]) == sig
            continue
        values, gap = evaluate(model, head, arm, cases, mode, ref)
        with file.with_suffix(".tmp").open("wb") as g:
            np.savez(g, values=values, gap=gap, sig=sig)
        file.with_suffix(".tmp").replace(file)
        if ix % 12 == 0:
            print(tag, mode, ix, round(time.monotonic() - tic, 2), gap, flush=True)


def summary(config, agent, mode):
    tag = Path(config).stem + "-" + agent
    seq = E.cases("dev")
    p = cpu_scores(config, agent, mode)
    samples = []
    gap = 0.0
    inputs = evidence(mode)
    for m in range(0, 96, 2):
        file = RUN / f"perturb-{tag}/{mode}-{m}.npz"
        with np.load(file) as a:
            identity = json.loads(str(a["sig"]))
            assert identity["model"] == p["checkpoint"] and identity["code"] == sha(__file__)
            assert identity["inputs"] == [list(k) for k in seq[m : m + 2]]
            samples.append(a["values"].astype(float))
            gap = max(gap, float(a["gap"]))
    x = np.concatenate(samples)
    assert x.shape == (96, 5, 7) and np.isfinite(x).all()
    # Output directions are in the current camera frame. Reduction pairs + and - at the same opportunity.
    effects = (x[:, [2, 4]] - x[:, [1, 3]]) / 0.50
    full = effects[:, :, :2]
    seen = effects[:, :, 2:4]
    across = lambda v: v[:, 0, 0]
    tangent = lambda v: v[:, 1, 1]
    growth = x[:, 1:, 4].reshape(-1, 2, 2).mean(2) / x[:, :1, 4]
    raw = np.stack([inputs[k]["cue"] for k in seq])

    def band(x):
        return [x.mean(), *ci(boots(len(x)) @ x / len(x))]

    response = {}
    for label, a, b in (
        ("reaction", across(full), tangent(full)),
        ("fixed_state", across(seen), tangent(seen)),
        ("neural_change", across(full - seen), tangent(full - seen)),
        ("input", raw[:, 0], raw[:, 1]),
        ("log_risk", np.log(growth[:, 0]), np.log(growth[:, 1])),
    ):
        response[label] = dict(
            across=band(a), along=band(b), gap=band(a - b), positive=int((a > 0).sum())
        )
    out = dict(
        identity=gap, prior_gap=x[:, :, 5:].max(), passive=p, response=response, per_walk=full, held=seen
    )
    save("boundary_" + tag + "_" + mode, out)
    print(
        tag,
        mode,
        "original",
        gap,
        "normal",
        response["reaction"]["across"],
        "along",
        response["reaction"]["along"],
        "held",
        response["fixed_state"]["across"],
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "score":
        for m in sys.argv[4].split(","):
            summary(sys.argv[2], sys.argv[3], m)
    else:
        for m in sys.argv[3].split(","):
            run(sys.argv[1], sys.argv[2], m)
            summary(sys.argv[1], sys.argv[2], m)
