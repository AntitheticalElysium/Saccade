"""Each arm leads. Its own step is binding on itself and both followers. Future labels are for scoring only."""

from importlib import import_module
import numpy as np
import time, copy, json, sys
import torch
from saccade import data as D, train as T, model as M
from .common import OLD, BANK, OUT, PRIOR_PKG
from .world import live, prev, worlds, ARMS
from .screen import run as interventions

R = import_module(PRIOR_PKG + "rollouts")
H = 32
seedof = prev.seedof


def engine_fork(data, panel, names, warm, origin):
    reports = {r["episode"]: r for r in json.load(open(OLD / "engine_forks.json")) if r["panel"] == panel}
    assert all(reports[k]["warm"] == warm for k in names)
    verified = np.array([reports[k]["verified"] for k in names])
    with np.load(OLD / f"engine_{panel}.npz") as archive:
        ref = {
            k: np.stack([archive[n + "_" + k] for n in names])
            for k in ("pos", "frames", "action", "reward", "end", "mob", "view", "alive")
        }
    c = data.copy()
    for k, value in [
        ("prev_action", ref["action"]),
        ("reward", ref["reward"]),
        ("terminated", ref["end"]),
        ("frames", ref["frames"]),
        ("position", ref["pos"] - origin[:, None]),
    ]:
        c[k] = data[k].clone()
        c[k][:, warm:] = torch.as_tensor(value, device=data["prev_action"].device)
    c["action"] = data["action"].clone()
    c["action"][:, warm:-1] = c["prev_action"][:, warm + 1 :]
    assert torch.equal(c["prev_action"][:, warm], data["prev_action"][:, warm])
    ref["verified"] = verified
    return c, ref


@torch.no_grad()
def real_ceiling(world, c, warm):
    with T.autocast(world.device, world.cfg):
        p, v = world.m.perception.periphery(c["frames"][:, warm - 1 :])
    b, l = p.shape[:2]
    classes = world.reader(p.flatten(0, 1).float(), v.flatten(0, 1).float()).view(b, l, 63, -1)
    return live.measured(p[:, :-1].float(), p[:, 1:].float(), classes[:, :-1], classes[:, 1:])


def categories(truepos, oldpos, mm, oldm):
    rc = truepos[:, None] + prev.OFF - oldpos[:, None]
    r, col = rc[:, :, 0] + 3, rc[:, :, 1] + 4
    inside = (r >= 0) & (r < 7) & (col >= 0) & (col < 9)
    before = np.take_along_axis(oldm, (r.clip(0, 6) * 9 + col.clip(0, 8)).astype(int), axis=1)
    return {"mob": mm, "appeared": inside & mm & ~before, "vanished": inside & before & ~mm}


@torch.no_grad()
def rollout(ws, seed, panel):
    path = OUT / f"dream_{seed}_{panel}.npz"
    if path.exists():
        return
    spec = json.load(open(BANK / "panels.json"))["panels"][panel]
    items = spec["items"][:32] if panel == "ordinary" else spec["items"]
    items = sorted(items, key=lambda r: r["length"])
    split = spec["split"]
    eps = {e.key: e for e in D.load_split(ws["native"].cfg)[split]}
    absolute, tiles, offset = prev.P.raw_labels(split)
    animals = R.entities(split)
    parts = OUT / ".parts" / path.stem
    parts.mkdir(exist_ok=True, parents=True)
    complete = []
    for left in range(0, len(items), 4):
        part = parts / f"{left}.npz"
        complete.append(part)
        if part.exists():
            continue
        start = time.monotonic()
        rows = {}

        def save(k, x):
            a = x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
            assert len(a) == n, (k, a.shape)
            rows.setdefault(k, []).append(a)

        games = [eps[r["key"]] for r in items[left : left + 4]]
        names = [e.key for e in games]
        n = len(names)
        warm = 128 if panel == "ordinary" else min(r["length"] for r in items[left : left + 4]) - H
        c0 = live.gather(ws["native"], games, [0] * n, warm + H, seedof(panel, left, "fix"))
        roots = np.array([offset[e.shard, e.slot] for e in games])
        origin = absolute[roots].astype(int)
        assert np.array_equal(c0["position"][:, warm - 1].cpu().numpy() + origin, absolute[roots + warm - 1])
        known = [R.Archive(absolute[r : r + warm].astype(int), tiles[r : r + warm]) for r in roots]
        base = {k: ws[k].prefix(c0, warm, seedof(panel, left, "warm")) for k in ("native", "spatial")}
        base["correction"] = base["native"]
        cls = {k: w.reader(base[k].p[:, 0].float(), base[k].v[:, 0].float()) for k, w in ws.items()}
        schedule = [("sample", key) for key in ARMS] + [("record", "native")]
        ceiling = {"record": {k: real_ceiling(ws[k], c0, warm) for k in ("native", "spatial")}}
        if panel != "ordinary":
            c1, ref = engine_fork(c0, panel, names, warm, origin)
            schedule.append(("engine", "native"))
            ceiling["engine"] = {k: real_ceiling(ws[k], c1, warm) for k in ("native", "spatial")}
        print(seed, panel, left, "prefix", warm, "ready", round(time.monotonic() - start, 1), flush=True)
        for policy, lead in schedule:
            engine = policy == "engine"
            c = c1 if engine else c0
            states = {k: base[k].fork() for k in ARMS}
            previous_cls = cls.copy()
            memory = [copy.copy(k) for k in known]
            for k in memory:
                k.seen = k.seen.copy()
            cumulative = torch.zeros_like(base[lead].xy)
            ever = np.ones(n, bool)
            for h in range(H):
                t = warm + h
                a = c["prev_action"][:, t : t + 1]
                random = seedof(panel, left, 0, h, "dream")
                actual = c["position"][:, t : t + 1] - c["position"][:, t - 1 : t]
                step = (
                    ws[lead].sampled_step(states[lead], a, seedof(panel, left, 0, h, "motion"))
                    if policy == "sample"
                    else actual
                )
                cumulative += step
                pos = (states[lead].xy + step)[:, 0].cpu().numpy() + origin
                truepos = (ref["pos"][:, h] if engine else absolute[roots + t]).astype(int)
                same = (pos == truepos).all(1)
                ever &= same
                if policy != "sample":
                    assert same.all()
                targets, masks = zip(*[m.score_at(x, t) for m, x in zip(memory, pos)])
                target = np.stack(targets)
                archive = np.stack(masks)
                valid = ref["verified"] & ref["alive"][:, h] if engine else np.ones(n, bool)
                oldpos = (ref["pos"][:, h - 1] if engine and h else absolute[roots + t - 1]).astype(int)
                mm = ref["mob"][:, h] if engine else R.mob_mask(truepos, roots + t, animals)
                oldm = ref["mob"][:, h - 1] if engine and h else R.mob_mask(oldpos, roots + t - 1, animals)
                groups = categories(truepos, oldpos, mm.astype(bool), oldm.astype(bool))
                factual = (ref["view"][:, h] if engine else tiles[roots + t, :63]).astype(int)
                real = R.factual_rgb(c["frames"][:, t])
                loc = pos[:, None] + prev.OFF
                groups.update(
                    new=(target < 0) & ((loc >= 0) & (loc < 64)).all(2),
                    archive=archive,
                    changed=(target >= 0) & (target != factual),
                )
                for k, m in groups.items():
                    save(k, m.sum(1))
                for k, x in dict(
                    episode=names,
                    policy=[policy] * n,
                    driver=[lead] * n,
                    h=[h + 1] * n,
                    valid=valid,
                    step=step[:, 0],
                    action=a[:, 0],
                    actual=actual[:, 0],
                    pose=same,
                    path=ever.copy(),
                    terminal=c["terminated"][:, t],
                ).items():
                    save(k, x)
                for k, arrays in ceiling["engine" if engine else "record"].items():
                    for field, y in zip(("tok", "cls", "conf"), arrays):
                        save(k + "_real_" + field, y[:, h])
                signals = None
                for name in [lead, *[k for k in ARMS if k != lead]]:
                    st = states[name]
                    last = st.p[:, 0].float()
                    w = ws[name]
                    new, z, rgb, out, rnll = w.generate(st, c, t, step, random, fixed=signals, quality=True)
                    if signals is None:
                        signals = out
                        fine = (
                            M.cell_pixels(M.crop(c["frames"][:, t : t + 1], out[0]))[:, 0].float() / 127.5 - 1
                        )
                    else:
                        assert all(torch.equal(x, y) for x, y in zip(signals, out))
                    assert torch.equal(st.xy, base[name].xy + cumulative)
                    assert torch.equal(st.xy, st.bank.frame[0])
                    assert not hasattr(st.bank, "pos")
                    cam = live.measured(last, new, previous_cls[name], z)
                    previous_cls[name] = z
                    for field, q in zip(("tok", "cls", "conf"), cam):
                        save(name + "_" + field, q)
                    pred = z.argmax(-1).cpu().numpy()
                    crop = (rgb - real).square().mean(-1).cpu().numpy()
                    save(name + "_rgb", crop.mean(1))
                    save(name + "_known", ((pred == target) & archive).sum(1))
                    save(name + "_correct", (pred == factual).sum(1))
                    save(name + "_fine", (w.last_fine - fine).square().mean((1, 2)))
                    save(name + "_reward", rnll)
                    for group, mask in groups.items():
                        save(name + "_" + group + "_rgb", (crop * mask).sum(1))
                save("fix", signals[0][:, 0])
                save("ended", signals[2][:, 0])
        data = {k: np.concatenate(v) for k, v in rows.items()}
        assert all(len(x) == n * H * len(schedule) for x in data.values())
        temp = part.with_suffix(".partial.npz")
        np.savez_compressed(temp, **data)
        temp.replace(part)
        print(
            seed,
            panel,
            left + n,
            "of",
            len(items),
            round(time.monotonic() - start, 1),
            "s",
            round(torch.cuda.max_memory_allocated() / 2**20),
            "MiB",
            flush=True,
        )
    data = {}
    for part in complete:
        with np.load(part) as a:
            for k, v in a.items():
                data.setdefault(k, []).append(v)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **{k: np.concatenate(v) for k, v in data.items()})
    temp.replace(path)


if __name__ == "__main__":
    torch.set_num_threads(2)
    seed = int(sys.argv[1])
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(2 * 2**30 / total, 0.4))
    if sys.argv[2:] == ["adapt"]:
        for it in (0, 128):
            interventions(seed, worlds(seed, it), it)
        sys.exit()
    ws = worlds(seed)
    for task in sys.argv[2:] or ("screen", "ordinary", "load", "replicate"):
        if task == "screen":
            interventions(seed, ws)
        else:
            rollout(ws, seed, task)
