"""One-step head substitutions on the 72 worlds outside the initial focus check."""

import numpy as np
from records import D, B, save, estimate, load as native
from cpu_mamba import torch, note, load
from cpu_mamba import M, cpu
import inspect

# Cancel the upper triangle symbolically on the reference CPU recurrence.
code = inspect.getsource(cpu)
d = dict(cpu.__globals__)
exec(
    code.replace("(b + h)[:, :, None, :] - torch.diag_embed(h)", "b[:, :, None, :] + (h[:, :, None, :] - torch.diag_embed(h))"), d
)
M.FunctionalMamba3.forward = d["cpu"]


@torch.no_grad()
def one(m, cfg, world, meta, evs):
    first = evs["first"][world]
    clock = meta["clock"][world].astype(int)
    take = first & (clock >= 64)
    sel = torch.from_numpy(clock[take])
    if not take.any():
        return None
    assert len(np.unique(meta["life"][world, take])) == int(take.sum())
    from cpu_mamba import encode, TRAIN

    a = m.belief.recollection
    blocks = []

    def start(b, inpt, kw):
        blocks.append(dict(inputs=inpt))

    def remember(b, inpt, out):
        blocks[-1].update(before=inpt[0], after=out[0], past=inpt[1])

    hh = m.belief.register_forward_pre_hook(start, with_kwargs=True)
    rr = a.register_forward_hook(remember)
    a.tally = []
    try:
        ev = encode(m, cfg, world)
        actual, _, st = TRAIN.live(m, cfg, ev["c"], ev["pe"], ev["e"], None, gen=None)
    finally:
        hh.remove()
        rr.remove()
        observations = a.tally
        a.tally = None
    answers = []
    winner = []
    probs = []
    baseline = []
    labels = []
    for ix in torch.unique(sel // 64):
        block = int(ix)
        data = blocks[block]
        raw, carry, seq = data["inputs"]
        p, x, past = data["before"][:, ::2], data["after"], data["past"]
        pos = sel[sel // 64 == block] - 64 * block
        _, _, _, _, orig = observations[block]
        age = (past.now[:, None, None] + torch.arange(p.shape[1])[:, None] - past.born[:, None]).clamp(min=1).float().log()
        # The stored block starts with eight empty prefix rows. Null participates in argmax.
        mass = orig.sum(-1, keepdim=True)
        pfull = torch.cat([(1 - mass).clamp_min(0), orig], -1)
        peak = pfull.argmax(-1)
        hard = torch.zeros_like(pfull).scatter_(-1, peak[..., None], 1.0)
        one_head = (torch.arange(4) == 0)[None, None, :, None]

        def remove(radius, neighbors=False):
            dx = (torch.arange(pfull.shape[-1]) - peak[:, :, :1, None]).abs()
            ok = (dx <= radius) & (peak[:, :, :1, None] > 0) & (torch.arange(pfull.shape[-1]) > 0)
            if neighbors:
                ok = ok & (dx != 0)
            post = pfull.masked_fill(one_head & ok, 0.0)
            return torch.where(one_head, post / post.sum(-1, keepdim=True).clamp_min(1e-20), pfull)

        cond = dict(
            soft=pfull,
            hard1=torch.where(one_head, hard, pfull),
            hard234=torch.where(one_head, pfull, hard),
            hard=hard,
            delete1=remove(0),
            neighbors=remove(2, True),
            window=remove(2),
            empty=pfull * 0,
        )
        winner.extend((peak[0, pos, 0] - 9).tolist())
        probs.append(pfull[0, pos].amax(-1))
        t = pos + 64 * block
        r = ev["c"]["reward"][0, t + 1]
        labels.append(r)
        scores = []
        for name, q in cond.items():
            w = q[..., 1:]
            told = torch.cat(
                [w @ past.what[:, None], w.sum(-1, keepdim=True), (w * age[:, :, None]).sum(-1, keepdim=True) / 8], -1
            )
            g = a.read(torch.cat([a.question.norm(p), told.flatten(-2)], -1))
            xm = x.clone()
            xm[0, 2 * pos] = p[0, pos] + g[0, pos]
            if name == "soft":
                torch.testing.assert_close(x, xm, rtol=0, atol=0)
            # The native blocking and incoming state are exact here. Each life contributes at most one intervention.
            for j in range(a.layer, 6):
                b = m.belief
                xm = xm + b.mixers[j](b.norms[j](xm), carry[j], seq, None)[0]
            post = m.belief.final_norm(xm)[0, 2 * pos + 1]
            if name == "soft":
                torch.testing.assert_close(post, actual[0, t + 1], rtol=0, atol=0)
            h = m.outcome.features(post, None)
            result = torch.stack([m.outcome.reward_logp(h, z) for z in (r, torch.ones_like(r), torch.zeros_like(r))], -1)
            scores.append(result)
        baseline.append(m.outcome.reward_logp(m.outcome.features(actual[0, t + 1], None), r))
        answers.append(torch.stack(scores, 1))
    origin = evs["life0"][world, take]
    winner = np.array(winner)
    paid = np.isin(winner, clock[first])
    assert ((winner[paid] >= 0) & (winner[paid] < origin[paid])).all()
    return dict(
        names=list(cond),
        world=np.full(len(sel), world),
        t=sel.numpy(),
        y=torch.cat(labels).numpy(),
        earlier=evs["earlier"][world, take],
        start=origin,
        top=winner,
        paid=paid,
        prob=torch.cat(probs).numpy(),
        score=torch.cat(answers).numpy(),
        ref=torch.cat(baseline).numpy(),
    )


def summarize(rows):
    y = rows["score"].astype(float)
    out = {}
    paid = rows["paid"]
    earlier = rows["earlier"] > 0
    for group, mask in dict(
        prior_hit=paid,
        prior_else=earlier & ~paid,
        naive=~earlier,
        all=np.ones_like(paid),
        prior_exact=paid & (rows["y"] == 1.0),
        same_life=(rows["top"] >= rows["start"]),
    ).items():
        live = rows["world"][mask]
        base = y[mask]
        loss = base[:, 0:1, 0] - base[:, :, 0]
        odds = base[:, :, 1] - base[:, :, 2]
        de = odds - odds[:, 0:1]
        scores = dict(zip(rows["names"], estimate(loss.T, live)))
        out[group] = dict(
            n=len(live),
            worlds=len(np.unique(live)),
            base=-base[:, 0, 0].mean(),
            loss=scores,
            log_odds=dict(zip(rows["names"], estimate(de.T, live))),
            peak=estimate([rows["prob"][mask, 0]], live)[0],
        )
        print(group, len(live), {k: np.round(v, 4).tolist() for k, v in scores.items()})
    out["max_abs_factual_logp_diff"] = float(np.max(abs(y[:, 0, 0] - rows["ref"])))
    save("first_effect", out)


def run():
    m, cfg = load()
    meta = dict(np.load(B / "craftax_metadata.npz"))
    ev = dict(np.load(B / "waking.npz"))
    others = np.setdiff1d(np.arange(144), np.unique(native("craftax", 2, "how-mamba")["rows"][:, 0].astype(int)))
    results = []
    for i in others:
        dest = D / "run" / f"first_exact_{i}.npz"
        if not dest.exists():
            r = one(m, cfg, i, meta, ev)
            if r is None:
                continue
            note(int(i), "n", len(r["world"]), int(r["paid"].sum()))
            np.savez_compressed(dest, **r)
        results.append(dict(np.load(dest)))
    stacked_rows = {k: np.concatenate([r[k] for r in results]) for k in results[0] if k != "names"}
    summarize(dict(stacked_rows, names=results[0]["names"]))


if __name__ == "__main__":
    run()
