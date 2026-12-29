"""Do the readers find the earlier episode and how useful are their fields?
This file examines Mamba. It does not modify a parent or teach event recall.
"""

import sys, inspect, gc, json
from unittest.mock import patch
import numpy as np
from forecast import setup, R, D, REVIEW


def collect(role, age, n, offset=0, step=1):
    p, x = setup(role, age)
    w, cfg = p.load()
    assert p.NEW
    torch = p.torch
    w.eval().requires_grad_(False)
    a = w.belief.recollection
    f = w.denoiser.place.fields
    commands = "executed" if role == "new" else "broken"
    assert commands in f.moments
    assert bool(f.on[list(f.moments).index("came")]) == (age > 1)
    fields = {k: [k] for k in [commands, "command", "surprised", "came", "belief"]}
    fields["both_actions"] = [commands, "command"]
    treatment = """        mass=w.sum(-1,keepdim=True)
        full=torch.cat(((1.-mass).clamp_min(0),w),-1)
        best=full.argmax(-1,keepdim=True)
        w=torch.zeros_like(full).scatter_(-1,best,1.)[...,1:]
        told ="""
    code = inspect.getsource(a.__class__.ask)
    assert code.count("        told =") == 1
    import textwrap, types

    ns = dict(a.__class__.ask.__globals__)
    exec(textwrap.dedent(code.replace("        told =", treatment)), ns)
    forced = types.MethodType(ns["ask"], a)
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    path = R / f"demand_{role}_{age}"
    path.mkdir(exist_ok=True)
    for index in np.linspace(0, 143, n, dtype=int)[offset::step]:
        name = path / f"{index:03d}.npz"
        if name.exists():
            continue
        memory = []
        torch.manual_seed(1267 + int(index))
        actual = p.TRAIN.live

        def keep(*args, **kw):
            out = actual(*args, **kw)
            memory.append(out[2])
            return out

        with torch.no_grad(), patch.object(p.TRAIN, "live", keep):
            ev = x.prep(w, cfg, int(index), check=True)
            clock = meta["clock"][index].astype(int)
            np.testing.assert_array_equal(np.flatnonzero(~ev["c"]["first"][0].numpy()), clock + 1)
            assert len(memory) == 1
            store = memory.pop()
            a.tally = []
            model = x.replay(w, ev, ev["theta"], "own")
            chk = np.abs(model - ev["base"])
            assert chk.mean() < 1.0e-4
            rows = []
            for block, (_, count, _, _, wt) in enumerate(a.tally):
                # Prior padding is eight rows. A winner of -1 represents no answer.
                all_weight = wt[0]
                mass = all_weight.sum(-1)
                best, arg = all_weight.max(-1)
                arg = (arg - 8).masked_fill((best <= (1 - mass)) | (best == 0), -1)
                assert torch.all(arg < block * 64)
                eff = mass.square() / all_weight.square().sum(-1).clamp_min(1e-30)
                rows.append(torch.stack([mass, eff, best, arg.float()], -1))
            history = torch.cat(rows)[clock].numpy()
            a.tally = None
            scores = {"own": model}
            codes, exists = store.split(f, slice(0, store.t))
            if role == "new":
                settled = exists[commands]
                # Store indices start after the eight blank context slots.
                # A completed transition has a command and no other slot may.
                at = cfg["data"]["context_prefix"] + clock
                np.testing.assert_array_equal(np.flatnonzero(settled[0].numpy()), at)
                recorded = codes[commands][0, at].float().argmax(-1) - 1
                np.testing.assert_array_equal(recorded.numpy(), meta["action"][index])
            for key, dropped in fields.items():
                allowed = {i: (torch.zeros_like(v) if i in dropped else v) for i, v in exists.items()}
                inputs = f.whole(codes, allowed)
                mem = dict(key=f.moment(codes, allowed, inputs), values=a.view(inputs))
                scores[key] = x.replay(w, ev, mem, "own")
                if age == 1 and key in ("surprised", "came"):
                    np.testing.assert_array_equal(scores[key], scores["own"])
            with patch.object(a, "ask", forced):
                scores["winner"] = x.replay(w, ev, ev["theta"], "own")
            v = np.stack(list(scores.values()), axis=1)
            assert np.isfinite(v).all() and np.isfinite(history).all()
            with name.with_suffix(".tmp").open("wb") as h:
                np.savez_compressed(h, names=list(scores), score=v, heads=history, clock=clock)
            name.with_suffix(".tmp").replace(name)
            del ev, store, history, model, allowed, mem, codes, exists
        p.note("row", index, role, age, np.mean(v[:, 0, 0] - v[:, -1, 0]))
        gc.collect()
    assert not torch.cuda.is_initialized()


def report(role, age, n):
    sys.path.insert(0, str(REVIEW))
    from paired import estimate

    path = R / f"demand_{role}_{age}"
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    label = dict(np.load(REVIEW / "waking.npz"))
    ids = np.linspace(0, 143, n, dtype=int)
    score, heads = [], []
    ordered = None
    for i in ids:
        with np.load(path / f"{i:03d}.npz") as z:
            if ordered is None:
                ordered = z["names"].tolist()
            else:
                assert ordered == z["names"].tolist()
            np.testing.assert_array_equal(z["clock"], meta["clock"][i])
            score.append(z["score"])
            heads.append(z["heads"])
    host = np.broadcast_to(ids[:, None], (len(ids), 2520))
    v = np.array(score, dtype=float)
    h = np.array(heads, dtype=float)
    clock = meta["clock"][ids].astype(int)
    late = clock + 1 >= 1265
    awake = ~meta["sleep"][ids]
    woke = label["woke"][ids]
    first = label["first"][ids]
    repeat = woke & label["had"][ids] & label["available"][ids]
    groups = dict(
        all=clock >= 0,
        late=late,
        late_awake=late & awake,
        late_asleep=late & ~awake,
        first=first & (clock >= 64),
        repeat=repeat,
        hit=late & awake & (meta["dhealth"][ids] < 0),
        benefit=late & awake & (meta["dhealth"][ids] > 0),
        steps=late & awake & (meta["action"][ids] < 5),
        do=late & awake & (meta["action"][ids] == 5),
    )
    back = np.full((len(ids), int(clock.max() + 1)), -1)
    k = np.arange(len(ids))[:, None]
    back[k, clock] = np.arange(clock.shape[1])
    top = h[:, :, :, 3].astype(int)
    assert np.all((top < clock[:, :, None] // 64 * 64) | (top == -1))
    ix = back[k[:, :, None], top.clip(min=0)]
    prior = (top >= 0) & (top < label["life0"][ids, :, None])
    event = (ix >= 0) & (top >= 0) & first[k[:, :, None], ix]
    here = event & ~prior
    assert not (here & ~label["had"][ids, :, None]).any()
    out = dict(role=role, age=age, ids=ids, keys=ordered, groups={})
    for gr, on in groups.items():
        if len(np.unique(host[on])) < 4:
            continue
        y = out["groups"][gr] = dict(n=int(on.sum()), games=int(len(np.unique(host[on]))))
        z = v[on]
        for nm, d in [("reward", 0), ("continuation", 1)]:
            loss = -z[:, 0, d]
            contrasts = [loss] + [z[:, 0, d] - z[:, j, d] for j in range(1, len(ordered))]
            y[nm] = dict(zip(ordered, estimate(contrasts, host[on])))
        for nm, x in dict(
            earlier_life=prior,
            prior_paid=prior & event,
            paid_in_life=here,
            peak=h[:, :, :, 2],
            total_mass=h[:, :, :, 0],
        ).items():
            y[nm] = estimate(x[on].T, host[on])
        y["event_top_count"] = here[on].sum(0)
        y["response_median"] = [
            np.median(h[on][:, j, 1][h[on][:, j, 0] > 0.5]) if np.any(h[on][:, j, 0] > 0.5) else None
            for j in range(4)
        ]
        y["null_fraction"] = np.mean(top[on] == -1, axis=0)
        if gr in ("late", "first", "repeat", "late_awake"):
            print(
                gr,
                y["n"],
                "base and effects",
                np.round([y["reward"][nm][0] for nm in ordered], 6),
                "same life",
                y["event_top_count"],
                "effective",
                y["response_median"],
            )
    (D / f"demand_{role}_{age}_{n}.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda v: v.tolist()) + "\n"
    )


if __name__ == "__main__":
    (report if sys.argv[1] == "report" else collect)(sys.argv[2], *map(int, sys.argv[3:]))
