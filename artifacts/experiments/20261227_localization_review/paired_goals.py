"""Same walk, two legal instructions. Private frozen replay with no teacher in the model."""

from pathlib import Path
import inspect
import json
import sys
import time
import numpy as np

H = Path(__file__).resolve().parent
WORLD = H.parents[1]
CACHE = Path.home() / ".cache/saccade_runs"
RAW = CACHE / "20261223_maze_judge/raw"
PANEL = CACHE / "20261223_maze_judge/panel/dev.npz"
JOIN = CACHE / "20261225_grown_together"
LEGACY = WORLD / "saccade_ap1_maze/p1_world1"
F = dict(np.load(PANEL))
ROOT = H / "run"


def cases(idx):
    g, j = F["mazes"][idx]
    with np.load(RAW / f"raw-{g:05d}.npz") as bag:
        goal, touched, actions, rewards = [
            bag[f"{j}_{n}"].astype(int) for n in ("goal", "touched", "action", "reward")
        ]
        colours = bag[f"{j}_colours"]
    n = len(colours)
    offered = np.where((F["count_maze"] == idx) & (F["count_touched"] >= 0))[0]
    rng = np.random.default_rng([427619, idx])
    output = []
    eligible = 0
    for k in offered:
        t = int(F["count_t"][k])
        h = F["count_touched"][k]
        if actions[t] != F["count_action"][k] or (t > 0 and ((touched[t - 1] >> h) & 1)):
            continue
        eligible += 1
        paid = h == goal[t]
        assert paid == bool(rewards[t])
        changes = np.flatnonzero(rewards[:t])
        s = int(changes[-1]) + 1 if len(changes) else 0
        assert np.all(goal[s : t + 1] == goal[t])
        barred = np.bitwise_or.reduce(touched[max(0, s - 1) : t], initial=0)
        valid = [x for x in range(n) if not (barred >> x & 1) and (x == h) != paid]
        if not valid:
            continue
        alt = int(rng.choice(valid))
        assert alt != goal[t]
        assert not (touched[max(0, s - 1) : t] >> alt & 1).any()
        output.append([idx, k, t, s, h, int(goal[t]), alt, int(paid), n])
    return np.array(output, dtype=int).reshape(-1, 9), eligible


def batch_live(TR):
    from textwrap import dedent

    s = dedent(inspect.getsource(TR.live))
    patches = [
        ("place.store(1, P + L", "place.store(len(embs), P + L"),
        ("model.belief.initial(1, dev)", "model.belief.initial(len(embs),dev)"),
        ("last = torch.zeros(1, 1,", "last = torch.zeros(len(embs), 1,"),
        ("torch.ones(1, 2,", "torch.ones(len(embs), 2,"),
        (
            "fresh=torch.arange(s.start, s.stop, device=dev)[None] == 0",
            "fresh=(torch.arange(s.start, s.stop, device=dev)[None] == 0).expand(len(embs),-1)",
        ),
        ('"valid": ok}', '"valid": ok.expand(len(embs),-1)}'),
    ]
    for a, b in patches:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    ns = dict(vars(TR))
    exec(s, ns)
    return ns["live"]


def judge(label, checkpoint, limit=96):
    import torch
    from unittest.mock import patch

    A = H.parent / "20261225_grown_together"
    pkg = A if label == "pilot" else H.parent / "20261227_ap16_mazes"
    sys.path[:0] = [str(pkg / "arm/maze"), str(A)]
    from saccade import train as TR, model as M, data as D
    import judge as J

    assert J.M is M and J.MAZE and J.DEV.type == "cuda"
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.73)
    checkpoint = int(checkpoint)
    base = "saccade_asking_maze" if label == "pilot" else "saccade_ap16_maze"
    path = WORLD / base / "p1_world1" / f"ckpt_{checkpoint:02d}.pt"
    ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    cfg = ck["cfg"]
    model = M.M0(cfg).cuda().eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    print("scoring", path, flush=True)
    many = batch_live(TR)
    target = ROOT / f"probes_{label}{checkpoint}"
    target.mkdir(exist_ok=True)
    tic = time.monotonic()

    def probability(x, y=None):
        q = model.outcome
        h = q.features(x, None)
        if y is None:
            y = torch.ones(x.shape[:-1], device=J.DEV)
        return q.reward_logp(h, y).float().exp()

    with torch.no_grad(), TR.autocast(J.DEV, cfg):
        for i in range(limit):
            dst = target / f"{i:03d}.npz"
            if dst.is_file():
                continue
            entries, eligible = cases(i)
            g, j = map(int, F["mazes"][i])
            ep = D.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
            old = []
            embed = model.belief.percept_embed

            def store(*args):
                old.append(embed(*args))
                return old[-1]

            with patch.object(model.belief, "percept_embed", store):
                w, st = J.life(model, cfg, [ep], [0, g, j], notes=False)
            e = torch.cat(old, 1)
            factual = probability(w["before"])[0]
            c = w["c"]
            actual_bin = probability(w["before"], c["reward"])[0]
            with np.load(RAW / f"raw-{g:05d}.npz") as z:
                colour = torch.as_tensor(z[f"{j}_colours"], device=J.DEV, dtype=c["felt"].dtype)
                goal = z[f"{j}_goal"].astype(int)
            # Use the sensed palette, including the exact normalization of
            # the collector. No teacher or privileged action is supplied.
            torch.testing.assert_close(colour[goal], c["felt"][0, :, -3:], rtol=0, atol=1e-6)
            delta = 0.0
            rows = []
            prefix = 0.0
            control = 0.0
            for a in range(0, len(entries), 7):
                panel = entries[a : a + 7]
                n = 1 + len(panel)

                def rep(x):
                    return x.expand(n, *x.shape[1:]).contiguous()

                copy = {k: rep(v) for k, v in c.items() if k != "frames"}
                for r, (_, _, t, s, _, _, other, _, _) in enumerate(panel, 1):
                    copy["felt"][r, s : t + 1, -3:] = colour[other]
                # All outputs are read strictly before this action's next
                # percept. Discard the suffix after every fork.
                # The pilot's synthetic random field uses a different
                # draw for every batch slot. It is a nuisance variable
                # in a within-episode intervention. Replay the actual
                # single-history field at every time in every lane.
                place = model.denoiser.place
                original = place.organs

                def coupled(view, obs, prefix, *args, source=st):
                    codes, available = original(view, obs, prefix, *args)
                    if "broken" in codes and checkpoint > 1:
                        allcodes, _ = source.split(place.fields, slice(8, source.t))
                        field = allcodes["broken"][0, obs["ts"][:, prefix:]]
                        codes["broken"] = field.to(codes["broken"].dtype)
                    return codes, available

                with patch.object(place, "organs", coupled):
                    before = many(
                        model,
                        cfg,
                        copy,
                        M.Percept(*[rep(z) for z in (*w["P"].parts(), w["P"].fix)]),
                        rep(e),
                        None,
                    )[0]
                pr = probability(before)
                delta = max(delta, float((pr[0] - factual).abs().max()))
                control = max(control, float((pr[0] - factual).abs().mean()))
                for r, (_, _, t, s, h, truth, alt, pay, _) in enumerate(panel, 1):
                    prefix = max(prefix, float((pr[r, : s + 1] - pr[0, : s + 1]).abs().max()))
                    rows.append(torch.stack([pr[0, t + 1], pr[r, t + 1]]))
                del copy, before, coupled
            assert control < 0.001 and prefix < 0.001, (i, control, prefix)
            res = torch.stack(rows).cpu().numpy() if rows else np.empty((0, 2))
            with dst.with_suffix(".tmp").open("wb") as out:
                np.savez_compressed(
                    out,
                    rows=entries,
                    pred=res,
                    from_start=factual.cpu().numpy(),
                    eligible=eligible,
                    factual=actual_bin.cpu().numpy(),
                    control=[delta, control, prefix],
                )
            dst.with_suffix(".tmp").replace(dst)
            del w, c, st, e
            if i % 6 == 0:
                D.shard.cache_clear()
            if i < 3 or i % 6 == 5:
                print(
                    i + 1,
                    len(entries),
                    control,
                    prefix,
                    round(time.monotonic() - tic, 1),
                    round(torch.cuda.max_memory_allocated() / 2**30, 3),
                    flush=True,
                )


def report(labels):
    from contacts import ci

    out = {}
    for label in labels:
        chunks = [dict(np.load(ROOT / f"probes_{label}/{i:03d}.npz")) for i in range(96)]
        g = np.concatenate([z["rows"] for z in chunks])
        pred = np.concatenate([z["pred"] for z in chunks])
        assert sum(int(z["eligible"]) for z in chunks) == 1218 and len(set(g[:, 1])) == len(g)
        print(label, "eligible", len(g), "max controls", np.stack([x["control"] for x in chunks]).max(0))
        idx, q, t, s, h, orig, alt, paid, k = g.T
        vals = np.stack([z["factual"][1:] for z in chunks])
        item = dict(rows=len(g), eligible=1218, controls=np.stack([x["control"] for x in chunks]).max(0))
        item["transition"] = np.stack([z["from_start"][1:] for z in chunks])
        if label.startswith("pilot"):
            z = np.load(JOIN / f"maze-{int(label[5:]):02d}-rewards.npz")["rows"]
            archive_error = np.abs(vals[z[:, 0].astype(int), z[:, 1].astype(int) - 1] - np.exp(z[:, 4]))
            item["archive_mean"] = archive_error.mean()
            item["archive_max"] = archive_error.max()
            print("archive", archive_error.mean(), archive_error.max())
            assert archive_error.mean() < 0.0005

        def record(name, data):
            right = np.where(paid == 1, data[:, 0], data[:, 1])
            wrong = np.where(paid == 0, data[:, 0], data[:, 1])
            table = {}
            for key, mask in dict(
                all=np.ones(len(paid), bool),
                small=k == 3,
                large=k == 6,
                paid=paid == 1,
                unpaid=paid == 0,
                before64=t < 64,
                later=t >= 64,
            ).items():
                table[key] = dict(
                    n=int(mask.sum()),
                    maps=len(np.unique(idx[mask])),
                    **{
                        tag: ci(v[mask], idx[mask])
                        for tag, v in [
                            ("yes", right),
                            ("no", wrong),
                            ("difference", right - wrong),
                            ("separates", (right > 0.5) & (wrong < 0.5)),
                        ]
                    },
                )
            item[name] = table
            x = table["all"]
            print(name, x["n"], np.round([x["yes"][0], x["no"][0], x["difference"][0], x["separates"][0]], 4))

        record("branch", pred)
        del item["transition"]
        if not out:
            for k0 in [1, 10]:
                old = np.load(LEGACY / f"readings_{k0:02d}/answers_dev.npz")["count"]
                record(f"previous{k0}", np.stack([old[q, orig], old[q, alt]], axis=-1))
        out[label] = item
    (H / "paired_goals.json").write_text(
        json.dumps(out, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "report":
        report(a[1:])
    elif a[0] == "count":
        z = np.concatenate([cases(i)[0] for i in range(96)])
        print("fixed cases", len(z), z[:, 7].sum())
    else:
        assert a[0] in ("pilot", "ap16")
        judge(a[0], *map(int, a[1:]))
