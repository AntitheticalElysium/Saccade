"""Check held-out Craftax gaze on factual, independently acquired histories."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_credit as GC, gaze_rollout as GR, model as M, train as T
from . import train as E

WARM, ACQUIRE, REPEATS = 96, 24, 2
LENGTH = WARM + ACQUIRE + 1
FRACTIONS = (.0, .2, .4, .6, .8)
METRICS = ("next_visual", "next_reward", "next_continuation")


@dataclass(frozen=True)
class Root:
    split: str
    episode: int
    key: str
    tick: int
    cohort: str


def panel(split, limit=100, monitor_limit=32):
    def roots(name, count, seed):
        rng = np.random.default_rng(seed)
        eps = split[name]
        groups = dict(terminal=[], ordinary=[], changed_reward=[], before_terminal=[])
        census = dict(episodes=len(eps), terminal=0, ordinary=0, changed_reward=0, before_terminal=0)
        for episode in rng.permutation(len(eps)):
            ep = eps[episode]
            f = D.episode_fields(ep)
            ts = np.arange(LENGTH - 1, ep.T + 1)
            reward = f["rewards"].numpy()[ts - 1]
            end = f["terminated"].numpy()[ts - 1]
            events = dict(terminal=ts[end], ordinary=ts[~end & (reward == 0)],
                          changed_reward=ts[~end & (reward != 0)])
            if len(events["terminal"]):
                at = int(events["terminal"][-1])
                ordinary = events["ordinary"]
                events["before_terminal"] = ordinary[(at - ordinary >= 4) & (at - ordinary <= 12)]
            for role, times in events.items():
                if not len(times):
                    continue
                census[role] += 1
                if name == "monitor" and role != "terminal":
                    continue
                group = groups[role]
                if len(group) < count:
                    tick = int(times[-1] if role == "terminal" else rng.choice(times))
                    group.append(Root(name, int(episode), ep.key, tick, role))
        return groups, census

    dev, census_dev = roots("dev", limit, 62125)
    monitor, census_monitor = roots("monitor", monitor_limit, 62124)
    term_keys = {q.key for q in dev["terminal"]}
    dev["before_terminal"] = [q for q in dev["before_terminal"] if q.key in term_keys]
    selected = [*dev["ordinary"], *dev["changed_reward"], *dev["terminal"], *dev["before_terminal"],
                *monitor["terminal"]]
    assert len({(q.split, q.key, q.cohort) for q in selected}) == len(selected)
    return selected, dict(dev=census_dev, monitor=census_monitor)


def extract(world, cfg, data, p, v, reads, record, carry, before, mem, glimpse, fix, windows, probe, noise, seed):
    """Use the native credit scorer on the acquired eight-frame context and the sampled final look."""
    n = len(fix)
    device = fix.device
    den = world.denoiser
    context = cfg["edm"]["shortcut"]["context_signal"]
    pct = M.shortcut_code(context, den.k_max.bit_length() - 1, den.k_max)
    tau = context / den.k_max
    t = WARM + ACQUIRE - 1
    past = slice(t - 8, t)
    code = torch.full_like(data["prev_action"][:, past], pct)
    pc, vc, ng = noise
    history = (pc[:, past], tau * glimpse + ng[:, past], vc[:, past])
    cache = GC.prefix_cache(den, history, code, data["prev_action"][:, past],
                            (mem, reads[:, past]), fix, None)
    current = (pc[:, t:t+1], ng[:, t:t+1], vc[:, t:t+1])
    nmem = (world.belief.memory(before), reads[:, t:t+1])
    obs = M.Percept(p, ng, v, data["fixation"])
    rows = torch.arange(n, device=device)
    time = torch.full_like(rows, t)

    reward_score = []
    logp = world.outcome.reward_logp

    def reward(h, r):
        actual = logp(h, r)
        reward_score.append(actual)
        return actual

    result = []
    for w in windows.split(4, dim=1):
        with patch.object(world.outcome, "reward_logp", reward):
            s = GC.scores(world, cfg, obs, data, reads, record, rows, time, w, probe, seed,
                          current, nmem, cache, carry)
        lp = reward_score.pop().reshape(n, -1).float()
        result.append(torch.stack((s[..., 1], lp, s[..., 0] - lp), -1))
    return torch.cat(result, 1)


@torch.no_grad()
def score_group(world, cfg, split, group, eye, seed):
    device = next(world.parameters()).device
    eps = [split[q.split][q.episode] for q in group]
    assert [q.key for q in group] == [ep.key for ep in eps]
    n = len(eps)
    rng = np.random.default_rng(seed)
    warm_look = D.fixation_prior(rng, (n, LENGTH))
    records = [[(i, i + 1, ts, *xy) for ts, xy in zip(range(q.tick - LENGTH + 1, q.tick + 1), warm_look[i])]
               for i, q in enumerate(group)]
    chunk = D.gather(eps, records)
    assert chunk["valid"].all() and (chunk["ts"][:, -1] == [q.tick for q in group]).all()
    data = T.tensors(chunk, device)
    data["first"][:, 0] = True
    raw, obs_fix = data["frames"], data["fixation"]
    enc = [world.perception.periphery(row) for row in raw.flatten(0, 1).split(16)]
    p, v = (torch.cat(z).unflatten(0, (n, LENGTH)) for z in zip(*enc))
    crop = M.crop(raw[:, :WARM], obs_fix[:, :WARM]).flatten(0, 1)
    g = torch.cat([world.perception.sharp(q) for q in crop.split(24)]).unflatten(0, (n, WARM))
    d = world.denoiser
    context = cfg["edm"]["shortcut"]["context_signal"]
    tau = context / d.k_max
    code = torch.full_like(data["prev_action"], M.shortcut_code(context, d.k_max.bit_length() - 1, d.k_max))
    reads, record = world.record.scan(world.record.input(p), data["first"], world.record.zero(n, device))
    emb = world.belief.percept_embed(M.Percept(p[:, :WARM], g, v[:, :WARM], obs_fix[:, :WARM]), record[:, :WARM])
    fields = ("reward", "terminated", "action")
    y, warm_carry = world.belief(world.belief.tokens(emb, *(data[k][:, :WARM] for k in fields)),
                                world.belief.initial(n, device))
    mean, std, temp = (eye["mean"].to(device), eye["std"].to(device),
                       torch.tensor(eye["settings"]["temperature"], device=device))
    head = E.ARM.LookHead(2 * d.W).to(device).eval()
    head.load_state_dict(eye["candidate"])
    roll = GR.Rollout(world, head, mean, std, temp, torch.ones((), device=device), 32, True)
    centres = roll.centres
    labels, agreement, all_looks, selected = [], [], [], []
    t = LENGTH - 2
    for rep in range(REPEATS):
        gen = torch.Generator(device=device).manual_seed(seed + 271 + rep)
        noise = (tau * p + (1 - tau) * torch.randn(p.shape, device=device, generator=gen),
                 tau * v + (1 - tau) * torch.randn(v.shape, device=device, generator=gen),
                 (1 - tau) * torch.randn((n, LENGTH, M.G, d.inp[1].in_features), device=device, generator=gen))
        probe = torch.randint(49, (n,), device=device, generator=gen)
        draws = torch.rand((n, ACQUIRE, 3), device=device, dtype=torch.float64, generator=gen)
        acq = slice(WARM, t + 1)
        full = GR.physical_base(d, noise[0][:, acq], noise[1][:, acq], reads[:, acq], code[:, acq],
                                data["prev_action"][:, acq])
        arms = [(str(f), f, "candidate") for f in FRACTIONS]
        if eye["version"] != eye["served_version"]:
            arms.append(("served_0.8", .8, "published"))
        traces, scores = {}, {}
        for name, fraction, whose in arms:
            head.load_state_dict(eye[whose])
            carry = M.carry_rows(warm_carry, slice(None))
            pred = y[:, -1:]
            b, f, z = [], [], []
            picks = []
            expose = torch.tensor(fraction, device=device)
            for j in range(ACQUIRE):
                frame = WARM + j
                s = slice(frame, frame + 1)
                belief_token = world.belief.memory(pred)
                valid = torch.ones(n, dtype=torch.bool, device=device)
                if fraction or frame == t and rep == 0:
                    tokens = GR.current_tokens(d, tuple(x[:, j:j+1] for x in full), belief_token, roll.rotary)
                    feat = GR.take_windows(tokens, roll.windows)
                    with torch.autocast(device.type, enabled=False):
                        ix, _ = E.ARM.GRADER.paired_choices(head, feat, mean, std, temp, expose, draws[:, j], valid)
                else:
                    ix = (49 * draws[:, j, 0]).long().clamp_max(48)
                picks.append(ix)
                xy = centres[ix, None]
                if frame == t:
                    args = (world, cfg, data, p, v, reads, record, carry, pred,
                            torch.cat(b[-8:], 1), torch.cat(z[-8:], 1), torch.cat(f[-8:], 1))
                    score = extract(*args, ix[:, None], probe, noise, seed + 381 + rep)
                    if not fraction and rep == 0:
                        query = torch.arange(49, device=device)[None].expand(n, -1)
                        common = extract(*args, query, probe, noise, seed + 381 + rep)
                        with torch.autocast(device.type, enabled=False):
                            pi = GR.probabilities(head, feat, mean, std, temp, torch.ones_like(expose))
                        uniform = common.mean(1)
                        got = (common * pi[..., None]).sum(1)
                        joint = common[..., 1:].sum(-1)
                        all_looks = torch.cat((got - uniform,
                                               (common[..., 0].amax(1) - uniform[:, 0])[:, None],
                                               (joint.amax(1) - joint.mean(1))[:, None]), -1).cpu().tolist()
                    scores[name] = score[:, 0].cpu().tolist()
                    break
                glimpse = world.perception.sharp(M.crop(raw[:, frame], xy[:, 0]))[:, None]
                x = world.belief.percept_embed(M.Percept(p[:, s], glimpse, v[:, s], xy), record[:, s])
                tok = world.belief.tokens(x, *(data[k][:, s] for k in fields))
                out, carry = world.belief(tok, carry, backend="contiguous")
                b.append(belief_token)
                f.append(xy)
                z.append(glimpse)
                pred = out[:, 1:]
            traces[name] = torch.stack(picks, dim=1)
            uniform = (49 * draws[..., 0]).long().clamp_max(48)
            inactive = draws[..., 1] >= fraction
            if not torch.equal(traces[name][inactive], uniform[inactive]):
                raise RuntimeError("A gaze arm changed an observation outside its exposure coin")
            same_history = (traces[name] == traces["0.0"]).all(1).cpu().numpy()
            np.testing.assert_allclose(np.asarray(scores[name])[same_history],
                                       np.asarray(scores["0.0"])[same_history], rtol=0, atol=2e-5)
        agreement.append({k: (v != traces["0.0"]).sum(1).cpu().tolist() for k, v in traces.items()})
        selected.append({k: v.cpu().tolist() for k, v in traces.items()})
        labels.append(scores)
    output = []
    for j, root in enumerate(group):
        output.append(dict(root=asdict(root), target_reward=float(data["reward"][j, -1]),
                           target_end=bool(data["terminated"][j, -1]),
                           scores={k: [r[k][j] for r in labels] for k in labels[0]},
                           changed_looks={k: [r[k][j] for r in agreement] for k in agreement[0]},
                           looks={k: [r[k][j] for r in selected] for k in selected[0]},
                           common=all_looks[j]))
    return output


def mean_ci(values, rng):
    values = np.asarray(values, np.float64)
    assert values.ndim == 1 and np.isfinite(values).all()
    sample = values[rng.integers(len(values), size=(6000, len(values)))].mean(1)
    return dict(mean=float(values.mean()), ci=np.quantile(sample, [.025, .975]).tolist(),
                lower=float(np.quantile(sample, .05)), n=len(values))


def summarize(rows):
    rng = np.random.default_rng(975637)
    cohort = {}
    for name in sorted({(x["root"]["split"], x["root"]["cohort"]) for x in rows}):
        groups = [x for x in rows if (x["root"]["split"], x["root"]["cohort"]) == name]
        assert len(groups) == len({x["root"]["key"] for x in groups})
        k = "/".join(name)
        common = np.asarray([x["common"] for x in groups])
        cohort[k] = dict(n=len(groups),
                         reward_values={str(r): sum(x["target_reward"] == r for x in groups)
                                        for r in sorted({x["target_reward"] for x in groups})},
                         common={m: mean_ci(v, rng) for m, v in zip(
                             (*METRICS, "oracle_visual", "oracle_joint"), common.T)})
        base = np.asarray([x["scores"]["0.0"] for x in groups], dtype=float).mean(1)
        stats = {}
        for f in groups[0]["scores"]:
            val = np.asarray([x["scores"][f] for x in groups], dtype=float).mean(1)
            delta = val - base
            counts = np.bincount(np.asarray([x["looks"][f] for x in groups]).flatten(), minlength=49)
            stats[f] = dict(scores={m: mean_ci(v, rng) for m, v in zip(METRICS, delta.T)},
                            uniform_mean=dict(zip(METRICS, base.mean(0).tolist())),
                            fraction_looks_changed=float(np.asarray([x["changed_looks"][f] for x in groups]).mean()/ACQUIRE),
                            most_visited=[dict(row=int(j//7+1), col=int(j%7+1), share=float(counts[j]/counts.sum()))
                                          for j in np.argsort(-counts)[:5]])
        cohort[k]["fractions"] = stats
    return cohort


def evaluate(checkpoint, out, limit, monitor_limit, device, group_size):
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = E.load(checkpoint)
    cfg, world = E.load_world(device)
    assert cfg == checkpoint["cfg"] and E.fingerprint(world) == checkpoint["fingerprint"]
    eye = checkpoint["eye"]
    assert eye["initialized"] and eye["credit_targets"] == GC.CREDIT_TARGETS
    split = D.load_split(cfg)
    roots, census = panel(split, limit, monitor_limit)
    assert len({x.key for x in roots} & {x.key for x in split["train"]}) == 0
    assert len({x.key for x in roots} & {x.key for x in split["final"]}) == 0
    start = perf_counter()
    rows = []
    for i in range(0, len(roots), group_size):
        group = roots[i:i+group_size]
        with T.autocast(device, cfg):
            rows.extend(score_group(world, cfg, split, group, eye, 680724 + i*17))
        if i % (group_size*10) == 0 or len(rows) == len(roots):
            print(json.dumps(dict(roots=len(rows), total=len(roots), seconds=perf_counter() - start)), flush=True)
    results = dict(update=checkpoint["update"], version=eye["version"], served_version=eye["served_version"],
                   census=census, criteria=METRICS, warm=WARM, acquire=ACQUIRE, repeats=REPEATS,
                   seconds=perf_counter() - start, cohorts=summarize(rows))
    (out / "paired_rows.json").write_text(json.dumps(rows, separators=(",", ":"), allow_nan=False) + "\n")
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(done=True, update=checkpoint["update"], sites=len(rows), seconds=results["seconds"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--monitor-limit", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.out, args.limit, args.monitor_limit, torch.device(args.device), args.group_size)
