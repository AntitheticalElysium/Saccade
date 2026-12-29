"""Chronological intervention on the observation stream to the recurrent core only."""

import json, time, sys
from pathlib import Path
from unittest.mock import patch
from base30 import C, B, D, E, TR, GPU, RUN, OLD, HERE, torch, np, check, sha, save
import physical29 as J
import curve29 as Q
from score29 import result
from contextlib import nullcontext


def material(panel):
    spec = json.loads((OLD / "separation_selection.json").read_text())
    assert spec["script"] == sha(OLD / "spans29.py") and spec["physical"] == sha(OLD / "physical29.py")
    return spec["samples"][panel]


def fixed(g, j, panel):
    mode = panel.split("_")[1]
    path = D.RUN / "linked_inputs" / f"{g}-{j}-{mode}.npz"
    assert sha(path) == material(panel)["files"][path.name]
    with np.load(path) as f:
        return dict(f)


def alter(tape):
    def apply(bridge, module, params, y):
        if params[-1] != 0:
            return y
        v, b, *_ = bridge.sense
        t = bridge.carry.path.shape[1]
        omitted = tape[:, t : t + v.shape[1]]
        with torch.autocast(device_type=v.device.type, enabled=False):
            encoded = bridge.head.listen(torch.cat((v.masked_fill(omitted[..., None], 0).mean(2), b), -1))
        return torch.stack((y[:, ::2] + encoded.to(y.dtype), y[:, 1::2]), 2).flatten(1, 2)

    return apply


def switches(masks, device):
    if masks is None:
        return nullcontext()
    tape = torch.as_tensor(masks, dtype=torch.bool, device=device)
    return patch.object(C.Route, "hear", alter(tape))


def gather(data, take):
    return tuple(x[take] if not isinstance(x, dict) else {k: y[take] for k, y in x.items()} for x in data)


def cutoffs(data, limit):
    return (C.section(data[0], 0, C.P + limit), C.section(data[1], 0, limit), data[2][:, :limit])


def readout(h, when, axis):
    return h[when] @ axis


def fields(g, j, rows, ids, codes):
    times, names, s, cell, cut, y, hit, pixels, _ = J.items(g, j)
    idx = rows["case"]
    t, cut, goal, s, cell = [x[idx] for x in (times, cut, y, s, cell)]
    truth, depth = J.raw(g)
    xyz = depth[j, s, cell, None] * J.RAYS[cell]

    def start(frame):
        points = J.turn(frame[s, 2], xyz[..., :2]) + frame[s, :2]
        return points[:, 0] - points[:, 1]

    legit = J.norm(start(truth[j]))
    raw = start(ids.astype(float))
    axis = J.dates[s[:, 0]] - J.dates[s[:, 1]]
    base = codes["base"].astype(float)
    cues = rows["target"].any(-1)
    first = cues.argmax(1)
    assert np.all((first >= cut) & (first < t))
    dot = lambda v: np.einsum("ncd,nd->nc", v, axis)
    changed = dict(
        reported=np.zeros_like(raw),
        gone=dot(base[cut]),
        before=dot(base[first]),
        after=dot(base[first + 1]),
        final=dot(base[t]),
        omitted=dot(codes["target"]),
        other=dot(codes["other"]),
    )
    out = dict(
        moved=J.norm(changed["final"] - changed["omitted"]),
        at=first,
        when=t,
        strict=rows["strict"],
        seen=rows["seen"],
        has_control=rows["has_control"],
    )
    for typ, target in (("objects", goal), ("rays", legit)):
        for name, d in changed.items():
            out[typ + "_" + name] = abs(J.norm(raw + d) - target)
    return out


@torch.no_grad()
def episode(model, head, arm, g, j, panel, rows, batch, verify=False):
    mode = panel.split("_")[1]
    data = C.block([(g, j, mode, 28439)])
    times = J.items(g, j)[0][rows["case"]]
    controls = (rows["target"], rows["other"])
    mask = np.stack(controls, 1).reshape(-1, 1001, 2)
    assert rows["has_control"].all() and np.array_equal(controls[0].sum((1, 2)), controls[1].sum((1, 2)))
    assert not (controls[0] & controls[1]).any()
    orders = times.repeat(2)
    old = Q.without_drawing(model, head, arm, data)
    true = old["field"][0]
    assert len(true) == 1001 and mask.any((-1, -2)).all()
    error = 0.0
    if verify:
        with switches(np.zeros_like(mask[:1]), C.DEV):
            act = Q.without_drawing(model, head, arm, data)
            for k in ("prior", "field", "noise", "posterior"):
                assert torch.equal(act[k], old[k]), k
    elif panel.startswith("dev_") and arm.name in ("direct", "joint"):
        with np.load(D.RUN / "evaluation-dev" / ("study-" + arm.name) / f"{mode}-{g}-{j}.npz") as f:
            error = float(np.max(np.abs(true.cpu().numpy() - f["field_full"])))
            assert error < 0.0001, error

    answers = []
    neural = []
    diffs = []
    for i in range(0, len(mask), batch):
        check()
        stop = min(i + batch, len(mask))
        t = orders[i:stop]
        length = min(1001, 64 * (int(t.max()) // 64 + 1))
        m = mask[i:stop, :length]
        take = np.zeros(len(t), dtype=int)
        forms = gather(cutoffs(data, length), take)
        with switches(m, C.DEV):
            out = Q.without_drawing(model, head, arm, forms)
        time = torch.arange(length, device=C.DEV)
        first = torch.tensor(m.any(2).argmax(1), device=C.DEV)
        before = time[None, :] <= first[:, None]
        prior = (out["field"] - true[:length]).abs().flatten(2).amax(-1)
        clock = torch.arange(len(t), device=C.DEV)
        visible = out["posterior"].float() - old["posterior"][0, :length].float()
        step = visible[clock, first].norm(dim=-1)
        drift = visible.norm(dim=-1)
        diffs.append(
            torch.stack([prior[before].max(), drift[before & (time[None] < first[:, None])].max()])
        )
        neural.append(step)
        answers.append(out["field"][clock, torch.as_tensor(t, device=C.DEV)])
    pulse = torch.cat(neural).cpu().numpy()
    peak = torch.stack(diffs).amax(0).cpu().numpy()
    assert peak.max() < 1.0e-4, peak
    replays = torch.cat(answers).cpu().numpy()
    codes = dict(base=true.cpu().numpy(), target=replays[::2], other=replays[1::2])
    score = fields(g, j, rows, data[1]["pose"][0].cpu().numpy(), codes)
    return dict(**score, neural=pulse[::2], secondary=pulse[1::2], gap=peak, reference=error)


def panels(panel):
    for g in range(2, 6) if panel.startswith("dev_") else range(136, 140):
        for j in range(24):
            x = fixed(g, j, panel)
            if len(x["case"]):
                yield g, j, x


def tagname(arm, panel):
    return "neural-" + arm + "-" + panel


def collect(armname, panel, verify=False):
    if GPU:
        TR.pin_kernels()
    model, head, arm, digest = E.opened("study.json", armname)
    group = tagname(armname, panel)
    folder = RUN / group
    folder.mkdir(exist_ok=True)
    sig = json.dumps(
        dict(
            arm=armname,
            panel=panel,
            agent=digest,
            protocol=sha(OLD / "separation_selection.json"),
            evaluator=E.source(),
            observer=sha(OLD / "curve29.py"),
            source=sha(__file__),
        ),
        sort_keys=True,
    )
    tic = time.monotonic()
    for i, (g, j, x) in enumerate(panels(panel)):
        file = folder / f"{g}-{j}.npz"
        if verify:
            x = {k: v[:2] for k, v in x.items()}
        elif file.exists():
            with np.load(file) as p:
                assert str(p["meta"]) == sig
            continue
        result = episode(model, head, arm, g, j, panel, x, 4 if GPU else 2, verify)
        if verify:
            assert result["neural"].max() > 0.0
            if armname == "local":
                assert result["moved"].max() == 0.0
            print(armname, result["neural"], result["gap"], result["moved"], flush=True)
            return dict(g=g, j=j, pulse=result["neural"], error=result["gap"], change=result["moved"])
        with file.with_suffix(".part").open("wb") as f:
            np.savez(f, meta=sig, **result)
        file.with_suffix(".part").replace(file)
        if i % 4 == 0:
            print(armname, panel, i, g, j, len(x["case"]), round(time.monotonic() - tic, 1), flush=True)


def report(name, panel):
    folder = RUN / tagname(name, panel)
    rows = []
    sig = set()
    for g, j, x in panels(panel):
        with np.load(folder / f"{g}-{j}.npz") as v:
            sig.add(str(v["meta"]))
            rows.append(dict(v))
    assert len(sig) == 1
    n = sum(len(k["moved"]) for k in rows)
    assert n == material(panel)["counts"][0]
    doc = dict(
        meta=json.loads(sig.pop()),
        cases=n,
        walks=len(rows),
        prior=max(float(w["gap"].max()) for w in rows),
        baseline=max(float(w["reference"]) for w in rows),
    )
    for tier in ("all", "strict", "seen"):

        def take(key):
            out = []
            for x in rows:
                v = x[key] if tier == "all" else x[key][x[tier]]
                out.append([len(v), v.sum()])
            return np.array(out)

        out = doc[tier] = {}
        for key in ("neural", "moved"):
            q = take(key)
            out[key] = result(q, q * np.array([1, 0]))
        for kind in ("objects", "rays"):
            z = {
                k: take(kind + "_" + k)
                for k in ("reported", "before", "after", "gone", "final", "omitted", "other")
            }
            out[kind] = {
                a + "-" + b: result(z[a], z[b])
                for a, b in (
                    ("final", "reported"),
                    ("final", "gone"),
                    ("final", "omitted"),
                    ("final", "other"),
                    ("after", "before"),
                    ("other", "omitted"),
                )
            }
    print(name, panel, n, doc["all"]["objects"]["final-omitted"]["difference"], flush=True)
    save(tagname(name, panel), doc)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        tests = {a: collect(a, "dev_poor", True) for a in ("direct", "joint", "local")}
        save("neural_checks", dict(source=sha(__file__), tests=tests))
    else:
        assert json.loads((HERE / "neural_checks.json").read_text())["source"] == sha(__file__)
        for panel in sys.argv[2].split(","):
            collect(sys.argv[1], panel)
            report(sys.argv[1], panel)
