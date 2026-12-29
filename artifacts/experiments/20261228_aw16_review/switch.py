"""A paired goal change on the first legal decision. The factual walk never takes a branch.
CPU smoke uses an untrained, deliberately nonzero motor. A score needs a real AW1.6 save.
"""

from pathlib import Path
import argparse, json, copy, time, sys, hashlib
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
A = HERE.parent / "20261228_aw16_motor"
sys.path.insert(0, str(A))
from aw16 import D, M, MO, settings, TR
from lessons import facts
from live import Agent, Eye

RAW = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw"
RUN = HERE / "run"
torch.set_num_threads(1)


def legal(e):
    f = facts()[e.key]
    n = len(f["colours"])
    with np.load(RAW / f"raw-{e.shard:05d}.npz") as h:
        px = h[f"{e.slot}_shown_pixels"][:1000]
        assert np.array_equal(f["colours"].numpy(), h[f"{e.slot}_colours"])
        truth = h[f"{e.slot}_goal"][:1000]
        earned = h[f"{e.slot}_reward"][:999] > 0
    assert np.array_equal(px >= 25, f["shown"][:, :n].numpy() > 0)
    k = np.arange(1000)
    act = f["teach"].numpy()[:, :n].astype("int64")
    old = k[:, None] - np.maximum.accumulate(np.where(px > 0, k[:, None], -9999), 0)
    forbid = np.r_[0, f["touched"].numpy().astype(int)[:999]]
    yes = (
        (f["noticed"].numpy()[:, :n] > 0)
        & (px == 0)
        & (act < 6)
        & np.r_[False, earned][:, None]
        & ((forbid[:, None] & (1 << np.arange(n))) == 0)
    )
    t, i, j = np.where(np.triu((act[:, :, None] != act[:, None, :]) & yes[:, :, None] & yes[:, None, :], k=1))
    rows = {}
    for a, b, c in zip(t.tolist(), i.tolist(), j.tolist()):
        assert (
            truth[a] != truth[a - 1] and (forbid[a] >> truth[a - 1]) & 1 and not ((forbid[a] >> truth[a]) & 1)
        )
        rows.setdefault(a, []).append([b, c, int(act[a, b]), int(act[a, c]), int(min(old[a, b], old[a, c]))])
    return rows


def catalogue(eps):
    listing = {e.key: legal(e) for e in eps}
    return {k: v for k, v in listing.items() if v}


def create(args):
    if args.device == "cpu":
        import processor
    if args.smoke:
        assert args.device == "cpu" and not args.checkpoint
        torch.manual_seed(1108)
        ck = torch.load(
            "artifacts/saccade_ap16_maze/p1_world1/ckpt_02.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        cfg = settings()
        m = M.M0(cfg)
        m.load_state_dict(ck["model"])
        pol = MO.Motor(cfg, sum(m.denoiser.place.fields.moments.values()))
        with torch.no_grad():
            rng = torch.Generator().manual_seed(2171)
            for v in pol.parameters():
                v.add_(torch.randn(v.shape, generator=rng) * 0.026)
        return (
            m.eval().requires_grad_(False),
            cfg,
            pol.eval().requires_grad_(False),
            Eye(m, cfg, ck["fixation_controller"]),
        )
    assert args.checkpoint
    from play import made

    return made(args.checkpoint, dev=args.device)


def fork(agent):
    """Independent state and generators. Parameter storage can be shared."""
    common = {id(z): z for z in [agent.model, agent.eye, agent.cfg, agent.motor, agent.model.denoiser.place]}
    alt = copy.deepcopy(agent, memo=common)
    assert alt.memory.t == agent.memory.t and alt.memory.point.data_ptr() != agent.memory.point.data_ptr()
    assert all(
        alt.dice[k] is not g and torch.equal(alt.dice[k].get_state(), g.get_state())
        for k, g in agent.dice.items()
    )
    return alt


@torch.no_grad()
def evaluate(parts, e, selected, seed, smoke):
    device = parts[2].start.device
    agent = Agent(*parts, 1, max(selected) + 1, seed)
    f = facts()[e.key]
    senses = D.episode_fields(e)
    views = senses["observations"]
    pay = torch.cat([torch.zeros(1), senses["rewards"]])
    geometry = senses["geometry"]
    prompt = senses["asked"]
    actual = senses["actions_taken"].long()
    colours = f["colours"].to(device)
    assert all(torch.isfinite(z).all() for z in (pay, geometry, prompt))
    result = []
    for t in range(max(selected) + 1):
        args = [z[t : t + 1].to(device) for z in (views, pay, geometry)]
        command = actual[t : t + 1].to(device)

        def record(br, ask):
            a, logits, fix = br.step(*args, ask, forced=command)
            draw = br.motor.drawn
            assert (draw[1][draw[3]] < agent.blank + t).all()
            return logits[0].cpu().clone(), fix.cpu().clone(), tuple(v.cpu().clone() for v in draw)

        if t in selected:
            assert float(pay[t]) > 0
            opts = sorted({k for i, j, *_ in selected[t] for k in [i, j]})
            counter = {}
            prior = fork(agent)
            prog = record(prior, prompt[t : t + 1].to(device))
            del prior
            for a in opts:
                br = fork(agent)
                ans = record(br, colours[a : a + 1])
                assert torch.equal(prog[1], ans[1]) and all(
                    torch.equal(x, y) for x, y in zip(prog[2], ans[2])
                )
                assert br.memory.t == agent.memory.t + 1
                counter[a] = ans[0]
                del br
            same = record(agent, prompt[t : t + 1].to(device))
            assert torch.equal(prog[1], same[1]) and torch.allclose(prog[0], same[0], atol=1e-6, rtol=1e-6)
            for i, j, a, b, age in selected[t]:
                scores = torch.stack([counter[i], counter[j]])
                take = scores.argmax(1)
                both = int(take.tolist() == [a, b])
                # Contrast the two likelihood assignments, cancelling either command's background rate.
                gain = float(scores[0, a] + scores[1, b] - scores[1, a] - scores[0, b])
                result.append(
                    dict(
                        game=e.key,
                        t=t,
                        goals=[i, j],
                        truth=[a, b],
                        age=age,
                        look=same[1].tolist()[0],
                        choices=take.tolist(),
                        both=both,
                        gain=gain,
                        changed=int(take[0] != take[1]),
                        max_abs_difference=float((scores[0] - scores[1]).abs().max()),
                        score=scores.tolist(),
                    )
                )
        else:
            agent.step(*args, prompt[t : t + 1].to(device), forced=command)
    return result


def stats(rows):
    out = {}
    for name, ok in [("all", lambda v: True), ("long", lambda v: v["age"] >= 65)]:
        valid = [v for v in rows if ok(v)]
        if not valid:
            continue
        lab, index = np.unique([v["game"] for v in valid], return_inverse=True)
        bag = np.random.default_rng(12017).integers(len(lab), size=(4000, len(lab)))
        n = np.bincount(index)
        group = dict(mazes=len(n), pairs=len(valid), moments=len(set((v["game"], v["t"]) for v in valid)))
        for key in ("both", "gain", "changed", "prefers"):
            score = np.asarray(
                [
                    v[key]
                    if key != "prefers"
                    else (1 if v["gain"] > 1e-6 else 0 if v["gain"] < -1e-6 else 0.5)
                    for v in valid
                ]
            )
            means = np.bincount(index, weights=score)[bag].sum(1) / n[bag].sum(1)
            group[key] = [float(score.mean()), *np.percentile(means, [2.5, 97.5]).tolist()]
        out[name] = group
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--catalog", action="store_true")
    cli.add_argument("--seed", type=int, default=8175)
    a = cli.parse_args()
    eps = {e.key: e for e in D.load_split(settings())["dev"]}
    questions = catalogue(eps.values())
    first = min((t, ep) for ep, q in questions.items() for t in q if t >= 65 and len(q[t]) >= 2)
    long = min((t, ep) for ep, q in questions.items() for t in q if any(v[-1] >= 65 for v in q[t]))
    print("first", first, "long", long, flush=True)
    full = [
        dict(game=ep, t=t, both=0, changed=0, gain=0, age=row[-1])
        for ep, q in questions.items()
        for t, rows in q.items()
        for row in rows
    ]
    base = stats(full)
    assert base["all"]["pairs"] == 863 and base["long"]["pairs"] == 375
    assert all(row[2] != row[3] for q in questions.values() for cases in q.values() for row in cases)
    if a.catalog:
        (HERE / "switch_panel.json").write_text(json.dumps(questions, indent=1) + "\n")
        return
    signature = "smoke" if a.smoke else hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    where = RUN / f"branches-{signature}-{a.seed}-{a.device}"
    where.mkdir(exist_ok=True, parents=True)
    if a.smoke:
        questions = {ep: {t: questions[ep][t]} for t, ep in (first, long)}
    parts = create(a)
    table = []
    tic = time.monotonic()
    for ep, q in questions.items():
        fn = where / (ep.replace(":", "-") + ".json")
        if fn.exists() and not a.smoke:
            part = json.loads(fn.read_text())
        else:
            e = eps[ep]
            part = evaluate(parts, e, q, a.seed + 24 * e.shard + e.slot, a.smoke)
            fn.write_text(json.dumps(part) + "\n")
        assert len(part) == sum(map(len, q.values()))
        table.extend(part)
        print(ep, len(table), round(time.monotonic() - tic, 1), flush=True)
    if a.smoke:
        assert max(v["max_abs_difference"] for v in table) > 1e-6
        result = dict(
            smoke=True,
            emphatically_untrained=True,
            branch_pairs=len(table),
            moments=len(questions),
            last_tested_step=max(v["t"] for v in table),
            new_instruction_max_logit_change=max(v["max_abs_difference"] for v in table),
            same_choice_for_both_goals=base,
        )
    else:
        result = dict(checkpoint=signature, seed=a.seed, device=a.device, measure=stats(table))
    (HERE / "switch_smoke.json" if a.smoke else where / "results.json").write_text(
        json.dumps(result, indent=1) + "\n"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
