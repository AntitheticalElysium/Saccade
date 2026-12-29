"""An identifiability test of the same head without the world. No fit is imported by the continuation."""

from base29 import torch, np, HERE, RUN, G, save, sha
from pathlib import Path
from functools import lru_cache
import sys, json, gc, time
from core29 import load, section
from training29 import ordering
import observation29 as O
import belief29 as B
import optics

SPEC = dict(batch=6, order=61093, groups=120, conditions=list(O.MODES), shards=list(range(10, 20)))
START = 1381


@lru_cache(maxsize=42)
def all_measured(g, m):
    return load(g, m, 28439)


@lru_cache(maxsize=10)
def separate(g):
    x = all_measured(g, "clean")["step"]
    return optics.integrate(
        torch.stack(
            [torch.from_numpy(O.motion(v.numpy(), g, j, "good", 63391)) for j, v in enumerate(x)]
        ).double()
    ).float()


def data(records, flavor):
    assert all(10 <= g <= 20 for g, *_ in records)
    sensors = [{k: v[j, :960] for k, v in all_measured(g, mode).items()} for g, j, mode, _ in records]
    r = {k: torch.stack([p[k] for p in sensors]) for k in sensors[0]}
    if flavor == "body":
        r["pairs"][..., :84] = 0.0
        r["body"][..., 21:] = 0.0
    if flavor == "swap":
        r["pairs"][..., :84] = r["pairs"][..., :84].roll(1, 0)
    if flavor == "second":
        ref = torch.stack([separate(g)[j, :960] for g, j, *_ in records])
    else:
        ref = torch.stack([all_measured(g, "clean")["pose"][j, :960] for g, j, *_ in records])
    return r, ref


def steps(head, records, flavor, opt=None):
    n = len(records)
    obs, ref = data(records, flavor)
    h = B.initial(n, "cpu", 0)
    blank = torch.zeros((n, 64, 256))
    test = opt is None
    out = []
    for t in range(0, 960, 64):
        part = section(obs, t, t + 64)
        messages = head.encode(part, t)
        pred = head.predict(h, part, messages, blank)
        loss, d, target, var, ok = B.movement(pred, obs["pose"][:, : t + 64], ref[:, : t + 64])
        h = pred.after()
        if not test:
            opt.zero_grad(set_to_none=True)
            (0.01 * loss).backward()
            clip = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            out.append([float(loss.detach()), float(clip), float(pred.risk.detach().mean())])
        else:
            gap = torch.arange(t, t + 64)[:, None] - torch.arange(t + 64)[None]
            err = (d - target).norm(dim=-1)
            undisturbed = target.norm(dim=-1)
            stats = []
            for lo, hi in [(5, 16), (17, 64), (65, 256), (257, 1000), (65, 1000)]:
                yes = (gap >= lo) & (gap <= hi)
                parts = [
                    torch.ones_like(var),
                    undisturbed,
                    err,
                    var.sqrt(),
                    (err.square() <= 4 * (np.sqrt(20) - 1) * var).float(),
                    d.norm(dim=-1),
                ]
                stats.append(torch.stack([(m * yes).sum((1, 2)) for m in parts], -1))
            out.append(torch.stack(stats, 1))
    if test:
        a = torch.stack(out).sum(0)
        return a[:, :, 1:] / a[:, :, :1]
    return np.asarray(out)


@torch.no_grad()
def assess(head, flavor):
    test = {}
    for mode in O.MODES:
        subset = {}
        for use in [flavor] if flavor == "body" else ["all", "swap"]:
            rows = []
            for j in range(0, 24, 6):
                rows.append(steps(head, [(20, k, mode, 28439) for k in range(j, j + 6)], use))
            x = torch.cat(rows).numpy()
            gain = x[:, -1, 0] - x[:, -1, 1]
            index = np.random.default_rng(910).integers(24, size=(8000, 24))
            boot = gain[index].mean(1)
            subset[use] = dict(
                mean=x.mean(0),
                wins=int((gain > 0).sum()),
                gain=[float(gain.mean()), *np.percentile(boot, [2.5, 97.5])],
                last=x[:, -1],
            )
        test[mode] = subset
    return test


def main(cases, seed=START):
    groups = ordering(SPEC)
    for name in cases:
        assert name in ("all", "body", "second")
        key = f"pressure_{name}_{seed}"
        torch.manual_seed(seed)
        h = B.Estimate("local")
        optimizer = torch.optim.AdamW(h.parameters(), lr=0.001, weight_decay=0.001)
        doc = dict(
            spec=SPEC,
            start=seed,
            advice=name,
            source={
                k: sha(HERE / k) for k in ["positive29.py", "belief29.py", "observation29.py", "stats.json"]
            },
            trace={},
            fit=[],
        )
        tic = time.monotonic()
        for i, records in enumerate(groups, 1):
            r = steps(h, records, name, optimizer)
            assert np.isfinite(r).all()
            doc["fit"].append(r.mean(0))
            if i % 10 == 0:
                print(
                    "progress", name, i, np.round(r.mean(0), 5), round(time.monotonic() - tic, 2), flush=True
                )
            if i % 40 == 0:
                batch = assess(h, name)
                doc["trace"][str(i)] = batch
                print(
                    "hold",
                    i,
                    name,
                    [(k, np.round(list(v.values())[0]["gain"], 4)) for k, v in batch.items()],
                    flush=True,
                )
                save(key, doc)
                torch.save(h.state_dict(), RUN / (key + ".pt"))
        gc.collect()


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(sys.argv[2]) if len(sys.argv) > 2 else START)
