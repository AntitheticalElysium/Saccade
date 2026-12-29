"""After training, replay all frozen short branches on the original code path.
Evaluate actual decisions, including those independent of teacher history.
"""

import gc, time
import numpy as np
from base import TR, D, torch, BASE, DIR, MAZE
import exam as E, judge as J
from records import B, save, ci, estimate, bootstrap


def select(n, take):
    pool = np.setdiff1d(np.arange(n), np.linspace(0, n - 1, min(n, 48)).astype(int))
    assert len(pool) >= take
    return pool[np.linspace(0, len(pool) - 1, take).astype(int)]


def metrics(rows):
    out = {}
    for label, k in [("visible", 0), ("hidden", 1), ("life", 2), ("changed", 3), ("angle", 4), ("new", 5)]:
        idx = rows[:, 2] == k
        if not idx.any():
            continue
        z = rows[idx]
        worlds, ids = np.unique(z[:, 0], return_inverse=True)
        out[label] = dict(cells=len(z), worlds=len(worlds), mean=z[:, 3:].mean(0))
    return out


@torch.no_grad()
def read(model, cfg, w, reader, split, take):
    tick = time.time()
    pics = []
    belief = []
    motor = []
    panel = J.Panel(split)
    with TR.autocast(J.DEV, cfg):
        for n in select(len(panel.worlds), take):
            ts, kinds = panel.frames(n)
            rare = np.argsort(-np.isin(kinds, E.FAR[1:]).sum(1), kind="stable")[:4]
            pick = np.sort(np.r_[rare, [j for j in np.argsort(-(kinds == 1).sum(1), kind="stable") if j not in rare][:4]])
            eps = panel.worlds[n]
            obs, st = J.life(model, cfg, eps, [0, eps[0].shard, eps[0].slot])
            st.rekey(w.fields, st.t)
            c = obs["c"]
            r, take_y = c["reward"][0], ~c["first"][0]
            ix = torch.arange(len(r), device=r.device)
            hidden = model.outcome.features(obs["before"][0], None)
            lp = model.outcome.reward_logp(hidden, r)
            belief.append(torch.stack([torch.full_like(ix, int(n)), ix, -lp], 1)[take_y].cpu().numpy())
            for j in pick.astype(int):
                t = int(ts[j])
                pred = J.draw(model, cfg, obs, st, t, False)[0]
                px = reader(pred, obs["P"].v[0, t].float())
                truth = J.coarse(c["frames"][0, t])
                e = (px - truth).square().mean(-1)
                lat = (pred - obs["P"].p[0, t]).square().mean(-1)
                k = torch.tensor(kinds[j], device=e.device)
                piece = torch.stack([torch.full_like(k, int(n)), torch.full_like(k, t), k, e.mean(0), lat.mean(0), e[0]], 1)
                pics.append(piece[k >= 0].float().cpu().numpy())
            del obs, st, c
        print("frames", len(pics), time.time() - tick, flush=True)
        games = E.games(cfg)
        for i in select(len(games), take):
            eps = games[i]
            life, st = E.lived(model, cfg, eps, int(i))
            st.rekey(w.fields, st.t)
            n = life["c"]["first"].shape[1]
            label, need = E.needs(eps, life["goal"][:n] if MAZE else None)
            begin = (
                np.sort(np.random.default_rng([3, int(i)]).choice(np.arange(3, n // 64), min(8, n // 64 - 3), replace=False)) * 64
            )
            for a in begin[::2]:
                win = E.Window(model, cfg, life, st, 0, int(a))
                y = E.answer(w, win)[8:].float()
                target = torch.as_tensor(label[a + 8 : a + 64], device=J.DEV)
                metric = -y.log_softmax(-1).gather(-1, target.clamp(max=y.size(1) - 1)[:, None])[:, 0]
                motor.append(
                    np.column_stack(
                        [
                            np.full(len(target), i),
                            a + np.arange(8, 64),
                            need[a + 8 : a + 64],
                            target.cpu().numpy(),
                            metric.cpu().numpy(),
                            y.argmax(-1).cpu().numpy(),
                        ]
                    )
                )
                del win
            del life, st
    print("motor", len(motor), time.time() - tick, flush=True)
    return dict(pics=np.concatenate(pics), belief=np.concatenate(belief), motor=np.concatenate(motor))


def compare(ref, other):
    z = ref["pics"]
    for n, f in [("pics", 3), ("belief", 2), ("motor", 4)]:
        np.testing.assert_array_equal(ref[n][:, :f], other[n][:, :f])
    out = {}
    for label, k in [("visible", 0), ("hidden", 1), ("life", 2), ("changed", 3), ("angle", 4), ("new", 5), ("all returns", -1)]:
        ids = (z[:, 2] == k) if k >= 0 else ((z[:, 2] >= 1) & (z[:, 2] <= 4))
        if not ids.any():
            continue
        x = z[ids]
        d = other["pics"][ids]
        ww, j = np.unique(x[:, 0], return_inverse=True)
        measures = out[label] = dict(cells=len(d), worlds=len(ww))
        w = bootstrap(len(ww))
        for a, s in enumerate(("pixel", "token", "pure")):
            measures[s] = ci((w @ np.bincount(j, d[:, 3 + a])) / (w @ np.bincount(j, x[:, 3 + a])) - 1)
            measures[s + "_ref"] = float(x[:, 3 + a].mean())
    y = ref["belief"]
    late = y[:, 1] >= (500 if MAZE else 1265)
    out["reward"] = dict(
        n=late.sum(), change=estimate([other["belief"][late, 2] - y[late, 2]], y[late, 0])[0], base=y[late, 2].mean()
    )
    y = ref["motor"]
    d = other["motor"]
    valid = y[:, 2] < 2
    if not MAZE:
        meta = np.load(B / "craftax_metadata.npz")
        z = meta["clock"].astype(int)
        back = np.full((len(z), z.max() + 2), -1)
        back[np.arange(len(z))[:, None], z] = np.arange(z.shape[1])
        i = y[:, 0].astype(int)
        t = back[i, y[:, 1].astype(int)]
        valid &= (t >= 0) & ~meta["sleep"][i, t]
    for k, mask in [("motor_old", valid & (y[:, 2] == 0)), ("motor_current", valid & (y[:, 2] == 1)), ("motor_all", valid)]:
        a = y[mask]
        b0 = d[mask]
        g = a[:, 0]
        score = estimate(
            [
                a[:, 3] == a[:, 5],
                (b0[:, 5] == a[:, 3]).astype(float) - (a[:, 3] == a[:, 5]),
                b0[:, 4] - a[:, 4],
                b0[:, 5] != a[:, 5],
            ],
            g,
        )
        out[k] = dict(n=len(g), worlds=len(np.unique(g)), base=score[0], acc=score[1], delta_nll=score[2], changed=score[3])
    return out


def evaluate(samples, tag, take):
    assert samples and not torch.is_grad_enabled()
    model, cfg, w = E.load(BASE / "ckpt_02.pt")
    split = D.load_split(cfg)
    torch.manual_seed(0)
    with TR.autocast(J.DEV, cfg):
        reader = J.Reader(model, cfg, [e for e in split["monitor"] if MAZE or e.world])
    result = []
    for j, (name, mm, mmotor) in enumerate(samples):
        model.load_state_dict(mm)
        if mmotor:
            w.motor.load_state_dict(mmotor)
        else:
            # A frozen external diagnostic, not trained on this trajectory.
            assert "world" in name.split("+")
        data = read(model, cfg, w, reader, split, take)
        if j == 0:
            ref = data
        cmp = compare(ref, data)
        result.append(dict(mode=name, relative=cmp))
        print(name, "pixel all returns", cmp["all returns"]["pixel"], "motor accuracy", cmp["motor_old"]["acc"])
        np.savez_compressed(DIR / "run" / f"{tag}_{j}.npz", **data)
        save(tag + "_quality", result)
        gc.collect()
