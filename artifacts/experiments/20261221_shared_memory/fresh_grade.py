"""Paired held-out law changes. No labels modify history or predictions."""

from pathlib import Path
from fresh import workspace, STEPS
import prepare
import study as S
from prepare import torch, np, DEV, T, I, guard, setup, R, cache
from importlib import import_module
import inspect, json, sys, time

B = workspace()


def copy(function, env, edit):
    src = inspect.getsource(function)
    for left, right in edit:
        assert left in src, left
        src = src.replace(left, right)
    dest = dict(inspect.unwrap(function).__globals__, **env)
    exec(compile(src, "<fixed-duration replay>", "exec"), dest)
    return dest[function.__name__]


def acquire():
    enc = import_module("artifacts.experiments.20261218_phase2.encode")
    m, ck = enc.init()
    eye = enc.EV.Evaluation(ck, B / "unused", True, DEV).rollout(m)
    # Preserve actual views but align the gaze random tape in all four conditions.
    src = inspect.getsource(enc.batch)
    discard = src[src.index("        # Store basis") : src.index("        for name, tensor")]
    replay = copy(
        enc.batch,
        dict(RUN=B),
        [
            ('int(meta["length"].max())', "int(meta['valid'].shape[1])"),
            ("718311 + g", "717621"),
            (discard, "        save=dict(p=p.half(), g=sharp.half(), v=v.half(), fix=fix.byte())\n"),
        ],
    )
    for g in range(4):
        if not (B / f"enc{g}.json").exists():
            guard()
            replay(m, eye, g, False)
    del m, eye, ck
    torch.cuda.empty_cache()


def open_data(m):
    env = dict(root=lambda i: B, cache=B)
    export = copy(prepare.capture, env, [("5000", str(STEPS))])
    for i in range(4):
        export(m, i)
    return copy(S.dataset, env, [("5000", str(STEPS))])(m, 0, 4)


@torch.no_grad()
def run():
    setup()
    if not (R / "fresh_manifest.json").exists():
        raise RuntimeError("Fresh collection has not passed.")
    acquire()
    m = I.model("control", DEV)
    d = open_data(m)
    s = copy(
        S.run_epoch,
        {},
        [("5000", str(STEPS)), ("i + 40", "i + 16"), ("len(activations), 40", "len(activations), 16")],
    )
    modes = ["percept", "percept+latent", "percept+none", "percept+pooled"]
    # Derive clean forecast features once for the forecast-side reference.
    net = S.Read("percept").to(DEV).eval()
    base = s(m, net, d, mode="base", keep=True)
    assert base.shape == (96, STEPS, 256)
    pred = []
    for ix in range(0, len(base), 4):
        with T.autocast(DEV, m.cfg):
            pred.append(
                m.outcome.features(torch.as_tensor(base[ix : ix + 4], device=DEV), None).cpu().float()
            )
    features = torch.cat(pred)
    output = import_module("output")
    flat = copy(output.run, {}, [("5000", str(STEPS))])
    forecast_data = features, d.l, d.r, d.dead, d.y
    allscores = {}
    for k in modes + ["head", "head_none"]:
        results = []
        for seed in (53782, 53783, 53784):
            guard()
            if k.startswith("head"):
                style = "all" if k == "head" else "none"
                net = I.Correction().to(DEV).eval()
                net.load_state_dict(
                    torch.load(I.cache / f"output_{style}_{seed}.pt", map_location=DEV, weights_only=True)
                )
                v = flat(m, net, forecast_data, style, "intact")
            else:
                net = S.Read(k).to(DEV).eval()
                net.load_state_dict(
                    torch.load(S.path(k, seed).with_suffix(".pt"), map_location=DEV, weights_only=True)
                )
                v, _ = s(m, net, d)
            assert v.shape == (96, STEPS, 2) and np.isfinite(v).all()
            results.append(v)
        allscores[k] = np.stack(results)
        print("checked", k, -allscores[k].sum(3).mean((0, 2)).reshape(4, 24).mean(1), flush=True)
    np.savez_compressed(
        cache / "fresh.npz",
        **allscores,
        rew=d.r.cpu().numpy(),
        dead=d.dead.cpu().numpy(),
        life=d.l.cpu().numpy(),
    )
    grade()


def grade():
    d = np.load(cache / "fresh.npz")
    w = np.random.default_rng(191123).multinomial(24, np.ones(24) / 24, 10000)
    results = {}
    paired = {}
    for key, ref in [
        ("percept", "percept+none"),
        ("percept+latent", "percept+none"),
        ("percept+pooled", "percept+none"),
        ("percept", "percept+pooled"),
        ("head", "head_none"),
    ]:
        tag = key + "-vs-" + ref
        loss = d[key].astype(float) - d[ref].astype(float)
        z = {}
        for pop, portion in [
            ("total", loss.sum(3)),
            ("quiet_reward", loss[:, :, :, 0] * (d["rew"] == 0)),
            ("other_reward", loss[:, :, :, 0] * (d["rew"] != 0)),
            ("continuation", loss[:, :, :, 1]),
        ]:
            each = portion.mean(2).reshape(3, 4, 24)
            entries = {}
            for nm, v in zip(
                [
                    "standard",
                    "clocks",
                    "damage",
                    "both",
                    "clocks_at_default",
                    "clocks_at_changed",
                    "interaction",
                ],
                [
                    each[:, 0],
                    each[:, 1],
                    each[:, 2],
                    each[:, 3],
                    each[:, 1] - each[:, 0],
                    each[:, 3] - each[:, 2],
                    each[:, 3] - each[:, 2] - each[:, 1] + each[:, 0],
                ],
            ):
                collapsed = v.mean(0)
                entries[nm] = dict(
                    mean=float(collapsed.mean()),
                    ci=np.quantile(w @ collapsed / 24, [0.0125, 0.9875]).tolist(),
                    seeds=v.mean(1).tolist(),
                    wins=int((collapsed > 0).sum()),
                    worst=float(collapsed.min()),
                )
                paired[tag + "__" + pop + "__" + nm] = v
            z[pop] = entries
        results[tag] = z
    np.savez_compressed(R / "fresh_scores.npz", **paired)
    S.save("fresh_scores", results)


if __name__ == "__main__":
    if "grade" in sys.argv:
        grade()
    else:
        run()
