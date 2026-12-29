"""Same walk and viewpoint in two physically distinct layouts. Which channel distinguishes them?"""

from base29 import torch, np, M, TR, SP, GPU, sha, save, HERE, RUN
import sys, time, json, gc
from sharing29 import check
import evaluate29 as E
import core29 as C
import read29 as R
import optics
from pathlib import Path

NAMES = ("full", "weight", "off", "content", "geometry", "mamba", "mamba_off", "control")


def branch(g, j, t, key, info, mode):
    inputs = C.block([(g, j, mode, 28439)], total=t + 1)
    alt = tuple({k: v.clone() for k, v in d.items()} if isinstance(d, dict) else d.clone() for d in inputs)
    c, b, _ = alt
    with np.load(RUN / f"doors/{key}-{mode}.npz") as x:
        assert json.loads(str(x["header"])) == info and str(x["source"]) == sha(HERE / "prepare_walls.py")
        ix = torch.from_numpy(x["index"].astype(int)).to(C.DEV)
        c["frames"][0, C.P + ix] = torch.from_numpy(x["image"]).to(C.DEV)
        z = SP.point(c["position"][0, C.P :])[..., 3].clone()
        z[ix] = torch.from_numpy(x["ranges"]).to(C.DEV)
        c["position"][0, C.P :] = optics.pack(b["pose"][0], z, b["step"][0])
        b["pairs"][0] = torch.from_numpy(x["points"]).to(C.DEV)
        b["body"][0] = torch.from_numpy(x["body"]).to(C.DEV)
        mask = x["mask"].copy()
    # Only patch positions affected by the wall are allowed to change, not the camera or motion.
    for n in ("frames", "position"):
        assert torch.equal(c[n][:, C.P + t - 65 : C.P + t], inputs[0][n][:, C.P + t - 65 : C.P + t])
    for op in (SP.eye, SP.view, SP.motion):
        assert torch.equal(op(c["position"]), op(inputs[0]["position"]))
    for n in inputs[0]:
        if n not in ("frames", "position"):
            assert torch.equal(inputs[0][n], c[n])
    return inputs, alt, mask


@torch.no_grad()
def deliver(model, head, arm, g, j, t, key, info, mode):
    base, changed, mask = branch(g, j, t, key, info, mode)
    seed = g * 24 + j + 187
    parent = arm.name == "parent"
    normal = "file" if parent else "full"
    a = R.replay(model, head, arm, base, torch.tensor([[t]]), mode=normal, seed=seed)
    b = R.replay(model, head, arm, changed, torch.tensor([[t]]), mode=normal, seed=seed)

    def ask(history):
        r = history[2]
        return r["field"], r["prefix"]

    def test(life, maps, template=base, fake=False):
        outputs = R.predict(
            model, arm, template, life, maps, repeat=4, chunk=4, seed=seed + 1, reveal=True, safety=fake
        )
        return {k: u[0, 0].cpu().numpy().copy() for k, u in outputs.items()}

    receive = lambda q: test(q, {normal: ask(q), "weight": ask(q), "off": ask(q)})
    f, l = receive(a), receive(b)
    # Every crossed read below keeps the original attention cache and current camera.
    archive = test((a[0], b[1], a[2]), {normal: ask(a)})[normal]
    geom = test(a, {normal: ask(b)})[normal]
    state = test((a[0], a[1], {**a[2], "prior": b[2]["prior"]}), {normal: ask(a), "off": ask(a)})
    placebo = test(a, {normal: ask(a)}, changed, True)[normal]
    assert np.array_equal(f[normal], placebo)
    if parent:
        assert np.array_equal(f[normal], geom)

    def pair(v, w):
        return np.stack([v, w])

    target = pair(*[h[2]["see"][0, t].float().cpu().numpy() for h in (a, b)])
    combos = [pair(f[k], l[k]) for k in (normal, "weight", "off")]
    if parent:
        combos[1] = combos[0]
    combos.extend(
        [
            pair(f[normal], archive),
            pair(f[normal], geom),
            pair(f[normal], state[normal]),
            pair(f["off"], state["off"]),
            pair(f[normal], placebo),
        ]
    )
    assert np.isfinite(target).all() and not np.array_equal(target[0, mask], target[1, mask])
    return dict(
        target=target,
        pred=np.stack(combos),
        mask=mask,
        pose_gap=float((a[2]["field"][:, t] - b[2]["field"][:, t]).norm()),
        state_gap=float((a[2]["prior"][:, t] - b[2]["prior"][:, t]).norm()),
    )


def run(config, agent, regime):
    if GPU:
        TR.pin_kernels()
    model, head, arm, digest = E.opened(config, agent)
    plan = json.loads((HERE / "wall_inputs.json").read_text())
    assert plan["source"] == sha(HERE / "prepare_walls.py") and regime in plan["regimes"]
    folder = RUN / f"open-{agent}-{regime}"
    folder.mkdir(exist_ok=True)
    tic = time.monotonic()
    sig = json.dumps(
        dict(ck=digest, package=E.source(), observer=plan["source"], code=sha(__file__)), sort_keys=True
    )
    for i, (name, z) in enumerate(plan["data"].items()):
        check()
        dest = folder / (name + ".npz")
        if dest.exists():
            with np.load(dest) as p:
                assert str(p["sig"]) == sig
            continue
        data = deliver(model, head, arm, z["g"], z["j"], z["time"], name, z, regime)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, key=name, sig=sig, order=np.array(NAMES), **data)
        dest.with_suffix(".part").replace(dest)
        if i % 5 == 0:
            print(agent, regime, i, name, z["time"], round(time.monotonic() - tic, 2), flush=True)
        C.D.shard.cache_clear()
        gc.collect()


def score(agent, regime):
    from score29 import result

    source = set()
    root = RUN / f"open-{agent}-{regime}"
    records = json.loads((HERE / "wall_inputs.json").read_text())["data"]
    measured = []
    for key in records:
        with np.load(root / (key + ".npz")) as x:
            assert tuple(x["order"]) == NAMES and str(x["key"]) == key
            source.add(str(x["sig"]))
            y, z = x["target"].astype(float)[:, x["mask"]]
            a, b = x["pred"].astype(float)[:, :, x["mask"]].transpose(1, 0, 2, 3)
            squared = lambda t: np.square(t).sum((1, 2))
            x0, x1 = squared(a - y), squared(b - z)
            response = ((b - a) * (z - y)).sum((1, 2))
            norm = float(((z - y) ** 2).sum())
            ok = (x0 < squared(a - z)) & (x1 < squared(b - y))
            assert np.allclose(response, 0.5 * (squared(a - z) + squared(b - y) - x0 - x1))
            assert response[-1] == 0
            measured.append((len(y), norm, response, ok, (x0 + x1) * 0.5))
    cnt, mass, dot, corr, err = map(np.array, zip(*measured))
    assert len(source) == 1 and len(cnt) == 56 and cnt.sum() == 239 and np.min(mass) > 0
    out = dict(source=json.loads(source.pop()), cells=int(cnt.sum()), walks=len(cnt))
    for i, key in enumerate(NAMES):
        project = result(np.stack([mass, dot[:, i]], 1), np.stack([mass, np.zeros_like(mass)], 1))
        v = project["difference"]
        cost = result(np.stack([cnt, err[:, i]], 1), np.stack([cnt, err[:, 0]], 1))
        out[key] = dict(
            projection=v,
            correct_direction=int((dot[:, i] > 0).sum()),
            both=int(corr[:, i].sum()),
            versus_full=cost,
        )
    print(
        agent,
        regime,
        [(key, round(out[key]["projection"][0], 4), out[key]["correct_direction"]) for key in NAMES],
    )
    save(f"walls_{agent}_{regime}", out)


if __name__ == "__main__":
    for mode in sys.argv[3].split(","):
        run(sys.argv[1], sys.argv[2], mode)
        score(sys.argv[2], mode)
