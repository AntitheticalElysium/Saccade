"""Replay the no-rereading wall comparison from HIDDEN in the isolated learner.
One suppressed measurement is completely absent. Counterfactual predictions stay private."""

import channel30 as A
from base30 import C, torch, np, sha, save, HERE, RUN, OLD, TR, check, GPU
import cues30 as U
from score29 import result
import physical29 as J
import sys, time, json
from unittest.mock import patch


def getnet(run):
    k, grad, seed = run.split("_")
    path = A.model_path(k, grad, int(seed))
    info = json.loads((HERE / ("scan_train_" + run + ".json")).read_text())
    assert (
        info["receipt"] == sha(path)
        and info["groups"] == 720
        and info["source"] == sha(A.__file__)
    )
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["key"] == run and len(ck["rows"]) == 720
    if k in ("common", "calendar", "compass"):
        import axes30

        assert ck["book"] == axes30.book()
        net = axes30.Candidate(k, int(seed))
    elif k in ("later", "lateref"):
        import later30

        assert ck["book"] == later30.recipe()
        net = later30.candidate(k, int(seed))
    else:
        assert ck["book"]["source"] == A.stamp()
        net = A.Candidate(k, int(seed))
    net.load_state_dict(ck["weights"])
    return net.eval().to(C.DEV), info["receipt"]


def perturb(inputs, head, mask):
    look, step, valid, base = inputs
    changed = look.masked_fill(mask[..., None], 0.0)
    signal = head.listen(torch.cat([changed.mean(2), step], -1))
    return changed, step, valid & ~mask, signal


@torch.no_grad()
def paired(agent, x, mask):
    original = agent.head.encode

    def encode(v, t):
        inp = original(v, t)
        return perturb(inp, agent.head, mask)

    with patch.object(agent.head, "encode", encode):
        return agent(x).prior()


def unpack(panel):
    rows = []
    for g, j, w in U.panels(panel):
        ts = J.items(g, j)[0][w["case"]]
        m = np.stack([w["target"], w["other"]], 1).reshape(-1, 1001, 2)
        assert (m.sum((1, 2)) > 0).all() and not (m[::2] & m[1::2]).any()
        assert np.array_equal(m[::2].sum((1, 2)), m[1::2].sum((1, 2)))
        rows.append((g, j, w, ts, m))
    return rows


def table(entries):
    result_set = {}
    for k in ("all", "strict"):

        def read(key):
            r = []
            for group in entries:
                v = group[key] if k == "all" else group[key][group[k]]
                r.append([len(v), v.sum()])
            return np.asarray(r)

        out = result_set[k] = {}
        a = read("moved")
        out["influence"] = result(a, a * np.array([1, 0]))
        for tag in ("objects", "rays"):
            for subject, alt in (
                ("final", "gone"),
                ("final", "omitted"),
                ("other", "omitted"),
                ("final", "reported"),
                ("after", "before"),
                ("final", "other"),
            ):
                out[tag + "_" + subject + "_" + alt] = result(
                    read(tag + "_" + subject), read(tag + "_" + alt)
                )
    return result_set


def combine(tables):
    assert len(tables) == 2
    results = []
    for x, y in zip(*tables, strict=True):
        row = {}
        for k, v in x.items():
            if k.startswith(("objects_", "rays_")) or k == "moved":
                row[k] = (v + y[k]) * 0.5
            else:
                assert np.array_equal(v, y[k])
                row[k] = v
        results.append(row)
    return results


@torch.no_grad()
def read(agent, run, panel, questions):
    mode = panel.split("_")[1]
    gaps, frames = [], []
    for n, (g, j, rows, ts, m) in enumerate(questions):
        check()
        data = {
            k: q[j : j + 1, :1001].expand(6, -1, *q.shape[2:]).contiguous().to(C.DEV)
            for k, q in A.trajectory(g, mode).items()
        }
        base = agent(data).prior()
        assert (base[0] == base).all()
        if n == 0:
            blank = torch.zeros(6, 1001, 2, dtype=torch.bool, device=C.DEV)
            assert torch.equal(base, paired(agent, data, blank))
        out = []
        for i in range(0, len(m), 6):
            num = min(6, len(m) - i)
            mask = torch.zeros((6, 1001, 2), device=C.DEV, dtype=torch.bool)
            mask[:num] = torch.as_tensor(m[i : i + num], device=C.DEV)
            y = paired(agent, data, mask)
            tick = torch.arange(1001, device=C.DEV)
            before = tick[None, :] <= mask[:num].any(2).int().argmax(1)[:, None]
            change = (y[:num] - base[:num]).abs().flatten(2).amax(-1)
            gaps.append(change[before].max())
            t = torch.as_tensor(ts.repeat(2)[i : i + num], device=C.DEV)
            out.append(y[torch.arange(num, device=C.DEV), t])
        y = torch.cat(out).cpu().numpy()
        coords = dict(base=base[0].cpu().numpy(), target=y[::2], other=y[1::2])
        pos = data["pose"][0].cpu().numpy()
        if panel.startswith("dev_"):
            rel = J.relation(
                g,
                j,
                dict(pose=pos, field_full=coords["base"]),
                data["selected"][0].cpu().numpy().astype(int),
            )
            with np.load(RUN / f"scan_{run}_{mode}.npz") as comp:
                for what in [
                    "full_later",
                    "full_gone",
                    "full_ray_later",
                    "full_ray_gone",
                ]:
                    pred = rel["distinct"][what]
                    ref = comp["distinct:" + what][(g - 2) * 24 + j]
                    assert np.max(abs(pred - ref)) < 1.0e-4, (
                        run,
                        what,
                        g,
                        j,
                        pred,
                        ref,
                    )
        score = U.fields(g, j, rows, pos, coords)
        frames.append(score)
    gap = float(torch.stack(gaps).max())
    assert gap < 0.0001, gap
    n = sum(len(x["moved"]) for x in frames)
    assert n == U.material(panel)["counts"][0]
    return frames, gap


def audit_writes():
    return dict(
        implementation=sha(__file__),
        analysis=sha(U.__file__),
        selection=sha(OLD / "separation_selection.json"),
    )


def run(names, panels):
    assert GPU
    TR.pin_kernels()
    torch.use_deterministic_algorithms(True)
    tic = time.monotonic()
    for panel in panels:
        questions = unpack(panel)
        cache = {}
        result_set = {}
        sources = audit_writes()
        for code in names:
            groups = []
            stat = result_set[code] = {}
            for seed in A.SEEDS:
                key = code + "_" + str(seed)
                agent, digest = getnet(key)
                rows, gap = read(agent, key, panel, questions)
                samples = table(rows)
                stat[seed] = dict(checkpoint=digest, prior_gap=gap, read=samples)
                groups.append(rows)
                del agent
            a = cache[code] = combine(groups)
            stat["mean"] = table(a)
            print(
                panel,
                code,
                round(time.monotonic() - tic, 1),
                [
                    np.round(stat["mean"]["all"][sk]["difference"], 4)
                    for sk in ("objects_final_gone", "objects_final_omitted")
                ],
                flush=True,
            )
        for k in result_set:
            differences = result_set[k]["comparisons"] = {}
            for m in result_set:
                if m == k:
                    continue

                def counts(arm, t):
                    return np.array([[len(r[t]), r[t].sum()] for r in cache[arm]])

                diff = differences[m] = {}
                for f in ("objects_final", "objects_gone", "rays_final", "rays_gone"):
                    diff[f] = result(counts(k, f), counts(m, f))
        save("scan_revised_" + panel, dict(agents=result_set, source=sources))


if __name__ == "__main__":
    run(sys.argv[1].split(","), sys.argv[2].split(","))
