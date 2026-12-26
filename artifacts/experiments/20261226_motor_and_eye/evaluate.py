"""New fits at a fixed age on the same examples. This reads no continuation checkpoints."""

from context import HERE, MAZE, TR, torch, E, np, frozen
from course import Offers, Motor, autocast
import pairs as pairs
import time, json
from context import F


def networks(cfg, f, paths):
    entries = []
    for r in paths:
        path = HERE / "run" / r
        for p in sorted(path.glob("*.pt")):
            z = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
            kind = z["kind"]
            mo = Motor(cfg, sum(f.moments.values()), kind).eval().requires_grad_(False)
            mo.load_state_dict(z["model"])
            mo.entries = 8192
            entries.append((r + "_" + kind, mo.cuda(), z["history"], z["labels"]))
    assert entries
    return entries


def feature(m, cfg, f, life, st, a, models):
    w = E.Window(m, cfg, life, st, 0, int(a))
    rng = torch.Generator("cuda").manual_seed(int(a))
    offered = Offers(models[0][1], f, st, w.seen, rng)
    results = []
    norms = []
    for tag, mo, *_ in models:
        vals = offered.for_motor(mo)
        answer = mo.decide(f, w.seen, vals)
        results.append(torch.stack([answer.logits[0, 8:], answer.early[0, 8:]], 1))
        a, b = answer.plan[0, 8:, 0].float(), answer.final[0, 8:, 0].float()
        den = a.norm(dim=-1).clamp_min(0.000001)
        norms.append(
            torch.stack(
                [
                    den,
                    b.norm(dim=-1),
                    mo.correct(b).float().norm(dim=-1) / den,
                    (b - a).norm(dim=-1) / den,
                    F.cosine_similarity(a, b, dim=-1),
                ],
                1,
            )
        )
        del vals, answer
    return [torch.stack(w, 1).float().cpu().numpy() for w in [results, norms]]


def hydrate(m, cfg, f, lives, i):
    obs, st = E.lived(m, cfg, lives, i)
    st.rekey(f, st.t)
    return obs, st


def metadata(i, lives, life):
    best, need = E.needs(lives, life["goal"] if MAZE else None)
    if not MAZE:
        return np.stack([best, need], 1)
    t = np.arange(len(best))
    goal = life["goal"]
    r = life["c"]["reward"][0].cpu().numpy()
    actions, known, ago, paid = pairs.told(lives, goal, r, t)
    np.testing.assert_array_equal(actions, best)
    g0, g1 = pairs.streams(lives, int(i))
    match = np.maximum.accumulate(np.asarray(g0[1]) != np.asarray(g1[1])) == 0
    return np.stack([best, need, known, ago, paid, goal, match], 1)


@torch.no_grad()
def run(args):
    model, cfg, ck = frozen("cuda")
    f = model.denoiser.place.fields
    nets = networks(cfg, f, args.models)
    TR.pin_kernels()
    games = E.games(cfg)
    pick = np.linspace(0, len(games) - 1, min(args.maps, len(games))).astype(int)
    t0 = time.time()
    dest = HERE / "run" / args.out
    dest.mkdir(exist_ok=True)
    signature = [(r, hh, n) for r, _, hh, n in nets]
    info = dest / "origin.json"
    if info.exists():
        assert json.loads(info.read_text()) == [list(v) for v in signature]
    info.write_text(json.dumps(signature, indent=1))
    columns = ["map", "t", "best", "need"] + (["known", "age", "paid", "goal", "matched_payments"] if MAZE else [])
    with autocast():
        for i in pick:
            p = dest / f"map_{i}.npz"
            if p.exists():
                continue
            sims = games[i]
            cases = []
            for seed in [int(i), int(i) + 1000] if MAZE else [int(i)]:
                obs, st = hydrate(model, cfg, f, sims, seed)
                cols = metadata(i, sims, obs)
                cells = []
                out = []
                if MAZE:
                    if seed == i:
                        tape = {k: obs["c"][k].detach().clone() for k in ("fixation", "action", "prev_action", "position")}
                    else:
                        for k, item in tape.items():
                            assert torch.equal(item, obs["c"][k])
                for a in pairs.windows(int(i), len(cols)):
                    t = np.arange(int(a) + 8, int(a) + 64)
                    cells.append(np.column_stack([np.full(len(t), i), t, cols[t]]))
                    out.append(feature(model, cfg, f, obs, st, int(a), nets))
                cases.append([np.concatenate(cells), *(np.concatenate(w) for w in zip(*out))])
                del obs, st
            with p.with_suffix(".part").open("wb") as h:
                np.savez_compressed(
                    h,
                    columns=columns,
                    inputs=np.stack([x for x, y, q in cases]),
                    pred=np.stack([y for x, y, q in cases]),
                    norms=np.stack([q for x, y, q in cases]),
                    names=[w[0] for w in nets],
                )
            p.with_suffix(".part").replace(p)
            print("scored", i, "elapsed", round(time.time() - t0, 2), "peak", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("all", len(pick))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--maps", type=int, default=48)
    args = p.parse_args()
    assert "/" not in args.out and ".." not in args.out and all(".." not in x for x in args.models)
    run(args)
