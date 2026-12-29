"""Causal S1 sampling. A test branch never writes into the observed history."""

import json
import time
from collections import defaultdict

import numpy as np
import torch

from saccade import model as M, train as T, data as D
from saccade.gaze_rollout import look
from .ap1 import generator, groups

# Frozen simulator labels from the pre-AP1 experiment. No experiment modules, trained weights or synthetic images.
PANEL = T.ROOT / "artifacts/experiments/20261215_motion_diagnosis/run"
FACTS = {
    "facts.npz": "b3a5a38e1fd854363a52fed2e73916ce5d0bf2a14ccdeceae0ae56a7a4ca39fd",
    "roots.json": "97413a1803603fb9f01f290d6efc8f4265e951b5e7fd173080763c762454bce2",
}
CONTROLS = 4096


def fork_panel(L, smoke):
    for name, digest in FACTS.items():
        if T.file_sha256(PANEL / name) != digest:
            raise ValueError("Simulator panel changed")
    manifest = [e for e in D.load_split(T.load_cfg())["dev"] if not e.world]   # the single lives
    names = {(e.shard, e.slot): e.key for e in manifest}
    if not smoke and (set(names) != set(zip(L["ep_shard"], L["ep_slot"]))):
        raise ValueError("Missing DEV games")
    by_key = {names[s, i]: j for j, (s, i) in enumerate(zip(L["ep_shard"], L["ep_slot"]))}
    roots = json.loads((PANEL / "roots.json").read_text())["roots"]
    facts = dict(np.load(PANEL / "facts.npz"))
    schedule = {}
    for i, root in enumerate(roots):
        if root["ep"] in by_key:
            e = by_key[root["ep"]]
            t = root["t"] + 1
            if t > L["ep_T"][e] or (e, t) in schedule:
                raise ValueError("Invalid engine target")
            schedule[e, t] = i
    if not smoke and len(schedule) != 192:
        raise ValueError("Incomplete engine panel")
    return schedule, facts, roots


def queries(ep, ts):
    out = defaultdict(list)
    for j, (e, t) in enumerate(zip(ep, ts)):
        if t < 1:
            raise ValueError("A forecast requires an earlier observation")
        out[int(e), int(t)].append(j)
    return out


def pick_cache(cache, ix):
    return {
        "t": cache["t"],
        "kv": [tuple(None if x is None else x.index_select(0, ix) for x in pair) for pair in cache["kv"]],
    }


def initial_bank(model, pos, uid):
    bank = M.PlaceStream(model.denoiser.place, len(pos), pos.device, 1)
    bank.read(pos, uid)
    return bank


def draw(evaluation, model, cache, bank, command, bp, record, seed):
    """All randomness is split from replay and matched between interventions."""
    den = model.denoiser
    device = bp.device
    memory = model.recall(bp, record)
    # A legal placeholder independent of both real and generated choices.
    placeholder = torch.ones((*command.shape, 2), device=device, dtype=torch.long)
    eye = evaluation.eye

    def choose(p, v):
        g = generator(device, seed + 1)
        pc, vc = M.context_noise((p, v), eye.context / den.k_max, g)
        u = torch.rand(command.shape, dtype=torch.float64, generator=g, device=device)
        return look(eye, pc, vc, memory[1], command, memory[0], u, bank.frame[0])

    head = model.outcome
    h = head.features(bp, None)
    g = generator(device, seed + 2)
    reward = head.sample_reward(h, g)
    stop = torch.rand(command.shape, device=device, generator=g) > head.cont_logit(h, reward).sigmoid()
    (p, crop, v), fix = M.sample(
        den,
        command,
        memory,
        placeholder,
        cache,
        bank.frame[0],
        evaluation.cfg,
        generator(device, seed),
        choose=choose,
        place=bank,
    )
    return dict(p=p[:, 0], v=v[:, 0], g=crop[:, 0], fix=fix[:, 0], r=reward[:, 0], term=stop[:, 0])


def branch_beliefs(model, cfg, r, t, actions):
    """What Mamba foresees of frame t [actions, 1, W] had each of the actions been given at t - 1, the last real frame: the life is lived again up to there, its memory included."""
    c = {k: r[k][: t + 1].to(actions.device)[None] for k in ("action", "prev_action", "reward", "terminated", "fix", "pos")}
    n = torch.arange(t + 1, device=actions.device)[None]
    c |= dict(fixation=c.pop("fix"), position=c.pop("pos"), first=n == 0, episode=n * 0 + 1, world=n * 0 + 1)
    P = M.Percept(*(r[k][: t + 1].to(actions.device).float()[None] for k in ("p", "g", "v")), c["fixation"])
    embed, out = r["embed"][: t + 1].to(actions.device).float()[None], []
    for a in actions:
        c["action"] = c["action"].clone()
        c["action"][:, t - 1] = a
        out.append(T.live(model, cfg, c, P, embed, None)[0][:, t : t + 1])
    return torch.cat(out)


def branch(evaluation, model, r, t, cache, lane, held, past, record, facts, roots, index):
    dev = record.device
    a = torch.as_tensor(facts["actions"][index, :, 0], device=dev, dtype=torch.long)[:, None]
    if int(r["prev_action"][t]) != roots[index]["recorded"]:
        raise ValueError("Fork time mismatch")
    b = branch_beliefs(model, evaluation.cfg, r, t, a)
    one = torch.tensor([lane], device=dev)
    same = pick_cache(cache, one)
    # A single RNG reset per action keeps diffusion, outcome and look random numbers identical.
    data = []
    for j, cmd in enumerate(a.split(1)):
        bank = held.pick(one)
        out = draw(evaluation, model, same, bank, cmd, b[j : j + 1], record[one], 4000000 + index * 7)
        # The diagnostic above never sees success. Compare against an awake branch using just
        # the sensed delta, with independent fork state and identical noise. A stop has zero delta.
        delta = facts["pos"][index, j, 0] - facts["initial"][index]
        if delta.any():
            last, uid, _ = held.frame
            pos = last.clone()
            pos[lane] += torch.as_tensor(delta, device=dev)
            sensed = past.fork()
            sensed.read(pos, uid)
            read = sensed.pick(one)
            conditional = draw(
                evaluation, model, same, read, cmd, b[j : j + 1], record[one], 4000000 + index * 7
            )
            out["sensed"] = conditional["p"]
        else:
            out["sensed"] = out["p"]
        h = model.outcome.features(b[j : j + 1], None)
        out["mean"] = (model.outcome.bin_logp(h).exp() * model.outcome.bin_value).sum(-1)[:, 0]
        data.append(out)
    return dict(
        index=index,
        previous=r["p"][t - 1].float(),
        **{k: torch.cat([o[k] for o in data]).float().cpu() for k in ("p", "v", "mean", "sensed")},
    )


def slice_chunk(records, lo, hi, dev):
    def field(r, k):
        a = r[k][lo:hi]
        # End padding is never queried. Repeating the final real value keeps look coordinates valid.
        if len(a) < hi - lo:
            a = torch.cat((a, r[k][-1:].expand(hi - lo - len(a), *a.shape[1:])))
        return a

    return {
        k: torch.stack([field(r, k) for r in records]).to(dev)
        for k in ("p", "g", "v", "fix", "b", "bp", "pos", "prev_action", "reward", "terminated")
    }


def scatter(buf, rows, tensors, limit):
    for k, v in tensors.items():
        a = v.detach().cpu()
        if k not in buf:
            buf[k] = torch.empty((limit, *a.shape[1:]), dtype=a.dtype)
        buf[k][rows] = a


@torch.no_grad()
def replay(evaluation, model, enc, L, ep, ts, *, control_count=CONTROLS):
    """Advance each real stream once. The generated observations on a branch are never committed."""
    plan = queries(ep, ts)
    schedule, facts, roots = fork_panel(L, evaluation.smoke)
    n = len(ep)
    n_control = min(control_count, n)
    cfg = evaluation.cfg
    dev = evaluation.dev
    base = {}
    side = {arm: {} for arm in ("prior", "zero_record", "held")}
    forks = []
    start = time.monotonic()
    horizons = np.zeros(len(enc), int)
    for e, t in list(plan) + list(schedule):
        horizons[e] = max(horizons[e], t)
    visited = np.zeros(n, int)
    den = model.denoiser
    for gidx, ids in enumerate(groups(horizons + 1, lanes=32, limit=2**30)):
        ids = ids[horizons[ids] > 0]
        B = len(ids)
        if not B:
            continue
        records = [enc[e] for e in ids]
        end = int(horizons[ids].max()) + 1
        uid = torch.arange(1, B + 1, device=dev)[:, None]
        bank = M.PlaceStream(den.place, B, dev, end)
        cache = den.new_cache()
        state = model.record.zero(B, dev)
        previous = None
        for lo in range(0, end, 8):
            hi = min(lo + 8, end)
            tile = slice_chunk(records, lo, hi, dev)
            before, after = model.record.scan(
                tile["p"], torch.zeros((B, hi - lo), device=dev, dtype=torch.bool), state
            )
            state = after[:, -1].clone()
            del after
            for t in range(lo, hi):
                if t and t % 512 == 0:
                    print(
                        "S1 replay",
                        gidx + 1,
                        "at",
                        t,
                        "of",
                        end,
                        "samples",
                        int(visited.sum()),
                        "elapsed",
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
                step = t - lo
                f = {k: v[:, step : step + 1] for k, v in tile.items()}
                pos = f["pos"]
                mem0 = before[:, step : step + 1]
                requests = [(j, lane) for lane, e in enumerate(ids) for j in plan.get((e, t), ())]
                tests = [(lane, schedule[e, t]) for lane, e in enumerate(ids) if (e, t) in schedule]
                controls = any(j < n_control for j, _ in requests)
                with T.autocast(dev, cfg):
                    if controls or tests:
                        # Snapshot before any access to the actual new pose.
                        held = bank.fork()
                        held.read(previous, uid)
                        for lane, index in tests:
                            forks.append(
                                branch(
                                    evaluation,
                                    model,
                                    records[lane],
                                    t,
                                    cache,
                                    lane,
                                    held,
                                    bank,
                                    mem0,
                                    facts,
                                    roots,
                                    index,
                                )
                            )
                    bank.settle(f["reward"], f["terminated"], f["prev_action"], model.outcome.surprise(f["bp"].float(), f["reward"], f["terminated"]))
                    bank.read(pos, uid)
                    if requests:
                        rows = np.array([j for j, _ in requests])
                        ix = torch.tensor([lane for _, lane in requests], device=dev)
                        active = rows < n_control
                        kv = pick_cache(cache, ix)
                        seed = 5000000 + gidx * 50000 + t * 5
                        bp = f["bp"][ix].float()
                        cmd = f["prev_action"][ix]
                        record = mem0[ix]

                        def sample(read, r):
                            return draw(evaluation, model, kv, read, cmd, bp, r, seed)

                        out = sample(bank.pick(ix), record)
                        scatter(base, rows, out, n)
                        if controls:
                            ix_cpu = rows[active]
                            select = torch.as_tensor(active, device=dev)
                            empty = initial_bank(model, pos[ix], uid[ix])
                            for arm, read, rec in [
                                ("prior", empty, record),
                                ("zero_record", bank.pick(ix), torch.zeros_like(record)),
                                ("held", held.pick(ix), record),
                            ]:
                                comp = sample(read, rec)
                                scatter(
                                    side[arm], ix_cpu, {k: comp[k][select] for k in ("p", "v")}, n_control
                                )
                        visited[rows] += 1
                    # The actual context pass resets the fixation after every generated branch.
                    actual = tuple(f[k].float() for k in ("p", "g", "v"))
                    cache = M.context_pass(
                        den,
                        actual,
                        f["prev_action"],
                        model.recall(f["bp"].float(), mem0),
                        f["fix"],
                        cache,
                        bank.frame[0],
                        cfg,
                        generator(dev, 7300000 + gidx * 50000 + t),
                        place=bank,
                        belief=f["b"].float(),
                    )
                    previous = pos
                if controls or tests:
                    del held
        print(
            "S1 replay",
            gidx + 1,
            "groups",
            int(visited.sum()),
            "of",
            n,
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if not (visited == 1).all() or len(forks) != len(schedule):
        raise RuntimeError("Incomplete or duplicated S1 query coverage")
    return base, side, (forks, facts, roots)
