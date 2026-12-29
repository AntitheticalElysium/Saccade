"""Prequential questions on complete, unbroken walks. Keep intervention components separate."""

import gc, os, json, hashlib, sys, time, math
from dataclasses import asdict, replace
from pathlib import Path
from collections import defaultdict
import numpy as np
from base29 import M, TR, SP, HERE, G, RUN, sha, save, SHA, GPU, torch, world
import core29 as C
import read29 as R
import belief29 as B
from training29 import signature

DEV = C.DEV
KEYS = [
    "full",
    "weight",
    "off",
    "file",
    "move",
    "deny",
    "other",
    "mismatch",
    "now",
    "no_chunks",
    "no_moments",
    "other_chunks",
    "fresh",
]
SIDE = ["now", "no_chunks", "no_moments", "other_chunks", "fresh"]


def source():
    return {name: sha(HERE / name) for name in ("read29.py", "evaluate29.py", "recurrence29.py")}


def roots(config, agent, step=None):
    doc = json.loads((HERE / config).read_text())
    arm = C.Arm(name=agent, **{**doc["base"], **doc["arms"].get(agent, {})})
    p = RUN / (doc["label"] + "-" + agent)
    state = p / ("latest.pt" if step is None else f"end-{step}.pt")
    return doc, arm, state


def opened(config, agent, step=None):
    model, cfg, parent = world(DEV)
    del parent
    doc, arm, state = roots(config, agent, step)
    head = C.frame29.Estimate(arm.mode, arm.power).to(DEV).requires_grad_(False).eval()
    if agent == "parent":
        assert not step
        return model, head, arm, SHA
    ck = torch.load(state, weights_only=True, mmap=True, map_location="cpu")
    sig = signature(arm, doc["spec"])
    assert ck["signature"] == sig and ck["completed"] == (step or doc["spec"]["groups"])
    model.belief.load_state_dict(ck["belief"])
    head.load_state_dict(ck["head"])
    return model, head, arm, sha(state)


def panel(g, j):
    assert g in range(2, 6)
    with np.load(R.PANEL) as p:
        k = np.flatnonzero((p["mazes"] == [g, j]).all(1)).item()
        table = p["cell_maze"] == k
        t = p["cell_t"][table].reshape(-1, 81)[:, 0]
        case = p["cell_label"][table].reshape(-1, 81)
        objects = p["cell_kind"][table].reshape(-1, 81)
        valid = sorted(np.argsort(-(case == 4).sum(1), kind="stable")[:8])
    assert len(valid) == 8 and (t[valid] >= 8).all()
    # An independent uniform sample from ordinary frames. It can include a return.
    ordinary = np.random.default_rng([23472, g, j]).choice(np.arange(8, 1001), 8, replace=False)
    return np.r_[t[valid], ordinary].astype(int), case[valid], objects[valid]


def train_panel(g, j):
    assert 10 <= g <= 20
    t = np.random.default_rng([5563, g, j]).choice(np.arange(65, 1000), 16, False)
    return t, np.zeros((8, 81), dtype=int), np.zeros((8, 81), dtype=int)


def label(g, j, domain):
    return panel(g, j) if domain == "dev" else train_panel(g, j)


def gauges(data, h, options):
    # Summaries against faithful relative movement. All labels enter only here.
    pose = data[1]["pose"]
    truth = data[2]
    t = torch.arange(16, pose.shape[1], 11, device=pose.device)
    offsets = torch.tensor([5, 16, 32, 64, 128, 256, 512, 768], device=pose.device)
    s = t[:, None] - offsets
    valid = s >= 0
    s = s.clamp_min(0)
    raw = pose[:, s, :2] - pose[:, t, None, :2]
    actual = B.rot(truth[:, s, :2] - truth[:, t, None, :2], pose[:, t, None, 2] - truth[:, t, None, 2])
    angles = B.clock(s) - B.clock(t)[:, None]

    def summarize(delta, prefix):
        err = (raw + delta - actual).norm(dim=-1)
        var = (prefix[:, t - 1, None] - prefix[:, s]).clamp_min(0) + 0.0001
        # Under the isotropic 2D t(4), the squared normalized radius has 95th percentile 4*(sqrt(20)-1).
        within = (err.square() <= 4 * var * (math.sqrt(20) - 1)).float()

        def avg(a):
            return (a * valid).sum(1) / valid.sum(0).clamp_min(1)

        return torch.stack([avg(err), avg(var.sqrt()), avg(within)], -1)

    out = [summarize(0, h["prefix"])]
    for name in options:
        field, prefix = options[name]
        out.append(summarize(angles[None] @ field[:, t].mT, prefix))
    return torch.stack(out, 1)


@torch.no_grad()
def measure(model, head, arm, records, conditions, domain="dev", repeat=4, chunk=24, eyes=None, force=None):
    panels = [label(r[0], r[1], domain) for r in records]
    sites = torch.as_tensor(np.stack([q[0] for q in panels]))
    d = C.block(records, eyes=eyes)
    extras = [k for k in conditions if k in SIDE]
    mode = force or ("file" if arm.name == "parent" else "full")
    # Stable seeds depend only on the ordered batch and split, never the arm.
    seed = 22270 + records[0][0] * 24 + records[0][1]
    view = R.replay(model, head, arm, d, sites, mode=mode, seed=seed, interventions=extras)
    logs = view[2]
    asks = R.answers(head, arm, d, view, [n for n in conditions if n != "earlier"])
    if "earlier" in conditions:
        lines = []
        origins = json.loads((HERE / "prior_check.json").read_text())["source"]
        for i, (g, j, mode, seed0) in enumerate(records):
            assert seed0 == 28439
            with np.load(RUN / "prior" / f"{g}-{j}-{mode}.npz") as f:
                assert json.loads(str(f["source"])) == origins and torch.equal(
                    torch.from_numpy(f["times"]), sites[i]
                )
                assert np.array_equal(f["pose"], d[1]["pose"][i].cpu().numpy())
                lines.append([f["d"], f["path"]])
        asks["earlier"] = tuple(
            torch.as_tensor(np.stack([a[k] for a in lines]), device=DEV) for k in range(2)
        )
    result = R.predict(model, arm, d, view, asks, repeat=repeat, seed=seed + 1, chunk=chunk)
    predictions = torch.stack([result[k] for k in conditions], 1)
    physical = {k: v for k, v in asks.items() if k not in ("weight", "off", "file", "move", "earlier")}
    g = gauges(d, logs, physical)
    assert torch.isfinite(predictions).all() and torch.isfinite(g).all()
    receipt = dict(
        table=np.array(conditions),
        gauges=np.asarray(["raw", *physical]),
        pose_errors=g.cpu().numpy(),
        screen=predictions.cpu().numpy(),
        t=sites.numpy(),
        surface=np.stack([p[1] for p in panels]),
        kind=np.stack([p[2] for p in panels]),
        likelihood=logs["forecast"].float().cpu().numpy(),
        reward=d[0]["reward"][:, C.P :].cpu().numpy(),
        eye=d[0]["fixation"][:, C.P :].cpu().numpy(),
        pose=d[1]["pose"].cpu().numpy(),
        risk=logs["noise"].cpu().numpy(),
    )
    # Preserve unrounded trajectory corrections for physical validation and comparison after disappearance.
    for name, (h, trace) in physical.items():
        receipt["field_" + name] = h.float().cpu().numpy()
    for name in extras:
        receipt["delta_h_" + name] = (
            (
                (logs["post_" + name].float() - logs["posterior"].float()).norm(dim=-1)
                / logs["posterior"].float().norm(dim=-1).clamp_min(1e-6)
            )
            .cpu()
            .numpy()
        )
    return receipt


def cases(domain):
    if domain == "dev":
        return [(g, j) for g in (2, 3, 4, 5) for k in range(2) for j in range(k, 24, 2)]
    assert domain == "stop"
    return [(20, j) for k in [0, 1] for j in range(k, 12, 2)]


def work(
    config, agent, mode, names, domain="dev", batch=2, reps=4, part=None, step=None, limit=None, forced=None
):
    if GPU:
        TR.pin_kernels()
    doc, arm, ck = roots(config, agent, step)
    model, head, arm, digest = opened(config, agent, step)
    sig = dict(
        sources=source(),
        arm=asdict(arm),
        checkpoint=digest,
        regime=mode,
        plan=doc,
        role=domain,
        batch=batch,
        draws=reps,
        step=step,
        asked=names,
        force=forced,
    )
    folder = (
        RUN
        / f"evaluation-{domain}"
        / (
            doc["label"]
            + "-"
            + agent
            + ("" if step is None else "-" + str(step))
            + (("-" + forced) if forced else "")
        )
    )
    folder.mkdir(exist_ok=True, parents=True)
    line = cases(domain)
    tic = time.monotonic()
    for k in range(0, len(line) if not limit else limit, batch):
        from sharing29 import check

        check()
        group = line[k : k + batch]
        if part is not None and group[0][0] != part:
            continue
        targets = [folder / f"{mode}-{g}-{j}.npz" for g, j in group]
        if all(z.exists() for z in targets):
            for p in targets:
                with np.load(p) as v:
                    assert json.loads(str(v["header"])) == sig
            continue
        t = time.monotonic()
        if GPU:
            torch.cuda.reset_peak_memory_stats()
        data = measure(
            model,
            head,
            arm,
            [(g, j, mode, 28439) for g, j in group],
            names,
            domain,
            repeat=reps,
            force=forced,
        )
        for i, ((g, j), dest) in enumerate(zip(group, targets)):
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    header=json.dumps(sig, sort_keys=True),
                    g=g,
                    j=j,
                    **{k: (v if k in ("table", "gauges") else v[i]) for k, v in data.items()},
                )
            dest.with_suffix(".part").replace(dest)
        pos = names.index("full") if "full" in names else names.index("file")
        print(
            agent,
            mode,
            k,
            group,
            round(time.monotonic() - t, 2),
            round(time.monotonic() - tic, 2),
            round(float(data["screen"][:, pos].mean()), 6),
            round(torch.cuda.max_memory_allocated() / 1e9, 3) if GPU else 0,
            flush=True,
        )
        if (k // batch) % 5 == 0:
            gc.collect()


if __name__ == "__main__":
    opts = json.loads((HERE / sys.argv[1]).read_text())
    agent = sys.argv[2]
    meta = opts["evaluation"]
    names = meta["modes"].get(agent, meta["modes"]["main"])
    for m in sys.argv[3].split(","):
        work(
            sys.argv[1],
            agent,
            m,
            names,
            meta["domain"],
            meta["batch"],
            meta["draws"],
            limit=int(sys.argv[4]) if len(sys.argv) > 3 + 1 else None,
        )
