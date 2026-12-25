"""An agent's whole past in one form, whichever world it lived in: for every moment, each part's code as the agent holds it, and what the simulator says was true.
Everything that differs between worlds is in this file. panel.py reads both with the same code.

    ./run.sh craftax gather.py NET SPLIT         # AP1.5, artifacts/craftax_persistent_v1
    ./run.sh maze gather.py NET SPLIT            # AP1 on Memory Maze, artifacts/maze_v2                               -> OUT/WORLD-NET-SPLIT.pt
        NET    trained: as it lives, looking where its own released eye does (kept in OUT/looks-WORLD-SPLIT.pt, for the others)
               untrained, untrained-1, ...: the same network before any training, given the same looks (each number its own first weights)
               random-looks: trained, its looks drawn at random
        SPLIT  monitor (to choose on) | judge

A list of pasts, one per world, each a dict of [moments, ...]:
    codes   sight [.., cells, 16], felt, belief [.., 256] (what Mamba gives out), inner [.., 2048] (what it carries: its 98,304 recurrent numbers, projected),
            command (-1: none), xy (where it senses it is, in cells or metres), asks, held [.., 8] (the address at which Mamba's own memory of situations asks
            now, and the one under which it keeps this moment: saccade/model.py Association)
    truth   view [.., 3, 4] and point [.., cells, 4] (space.py: what each cell shows, in the world, and how far), kind [.., cells] (what stood there),
            state, hidden, after [.., facts] (what followed over HORIZON steps; nan: not known), light, heading; gain (the reward that arrives with each moment),
            end (the last moment of its life). glow [.., 8]: the light, as the agent senses it
"""
import importlib.util, sys
from pathlib import Path

import numpy as np
import torch

HERE, OUT = Path(__file__).resolve().parent, Path.home() / ".cache/saccade_runs/20261225_recall_panel"
ROOT, DEV, HORIZON = HERE.parents[2], "cuda", 8
spec = importlib.util.spec_from_file_location("space", HERE.parent / "20261222_maze_3d/saccade/space.py")
SP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SP)


def network(checkpoint, net):
    from saccade import model as M, train as TR
    TR.pin_kernels()
    ck = torch.load(ROOT / checkpoint, weights_only=False, map_location="cpu", mmap=True)
    name, _, seed = net.partition("-")
    torch.manual_seed(int(seed) if name == "untrained" and seed else 0)
    m = M.M0(ck["cfg"])
    if name != "untrained":
        m.load_state_dict(ck["model"])
    return m.to(DEV).eval().requires_grad_(False), ck


class Quiet:
    """The look pass's audit, when nobody audits."""
    before = after = lambda self, *a: None


def own_eye(m, ck):
    """The agent's released eye, as it looks in use (saccade/eval/ap1.py acquire): each look from the belief that its earlier looks left."""
    from saccade import gaze_rollout as GR
    e, cfg = ck["fixation_controller"], ck["cfg"]
    r, eyes = cfg["fixation"]["predictive_eye"], {}
    assert e["served_version"], "this agent's eye was never released"
    head = GR.LookHead(2 * m.denoiser.W, r["hidden"]).to(DEV).eval().requires_grad_(False)
    head.load_state_dict(e["published"])
    how = (head, e["mean"].to(DEV), e["std"].to(DEV), *(torch.tensor(float(r[k]), device=DEV) for k in ("temperature", "inference_share")), r["record_tile"], True)

    def choose(c, seed):
        B, L = c["first"].shape
        if B not in eyes:                                                # (each keeps a compiled graph for its number of worlds)
            eyes.clear()
            eyes[B] = GR.Rollout(m, *how)
        u = torch.rand((B, L), dtype=torch.float64, device=DEV, generator=torch.Generator(DEV).manual_seed(seed))
        pick, _ = eyes[B](c, 0, m.belief.initial(B, DEV), torch.zeros(B, 1, cfg["belief"]["width"], device=DEV), m.record.zero(B, DEV), u,
                          cfg["shortcut"]["context_signal"], seed, Quiet())
        return eyes[B].centres[pick]
    return choose


@torch.no_grad()
def live(m, cfg, eps, lives, seed, looks):
    """The agent lives each of these worlds from its first moment. looks: a function of the worlds' chunk (its eye), or the looks themselves, world by world.
    -> per world: its recorded fields and its codes; Mamba's tokens and first frames, for carried(); its looks."""
    from saccade import data as D, train as TR
    recs = [[(i, w + 1, t, 1, 1) for i in world for t in range(eps[i].T + 1)] for w, world in enumerate(lives)]
    ends = [len(r) for r in recs]
    c = TR.tensors(D.gather(eps, [r + [None] * (max(ends) - len(r)) for r in recs], cfg["memory"].get("sensor")), DEV)
    B, L = c["first"].shape
    if callable(looks):
        c["fixation"] = looks(c, seed)
    else:
        for f, k in zip(c["fixation"], looks):
            f[:len(k)] = k.to(DEV)
    p, e, v, state = [], [], [], m.record.zero(B, DEV)
    with torch.autocast("cuda", torch.bfloat16):
        for a in range(0, L, 256):
            s = slice(a, a + 256)
            P = m.perception(c["frames"][:, s], c["fixation"][:, s])
            _, after = m.record.scan(P.p, c["first"][:, s], state)
            state = after[:, -1].clone()
            p.append(P.p.float()), v.append(P.v.float()), e.append(m.belief.percept_embed(P, after))
        x = m.belief.tokens(torch.cat(e, 1), *(c[k] for k in ("reward", "terminated", "action", "felt") if k in c))
        y, _ = m.belief(x, m.belief.initial(B, DEV), c["first"].long().cumsum(1).repeat_interleave(2, 1), fresh=torch.arange(L, device=DEV).expand(B, -1) == 0)
    p, y, c["glow"] = torch.cat(p, 1), y[:, ::2].float(), torch.cat(v, 1)
    return [({k: v[i, :n] for k, v in c.items()}, p[i, :n], y[i, :n], (x[i:i + 1, :2 * n].half(), c["first"][i:i + 1, :n]), c["fixation"][i, :n].cpu()) for i, n in enumerate(ends)]


def everyone(net, split, world, checkpoint, eps, lives, at_once):
    """live() for every world, a few at a time."""
    m, ck = network(checkpoint, net)
    kept, tapes, rng = OUT / f"looks-{world}-{split}.pt", [], np.random.default_rng(5)
    eye = own_eye(m, ck) if net == "trained" else None
    given = [torch.from_numpy(rng.integers(1, 8, (sum(eps[i].T + 1 for i in w), 2))) for w in lives] if net == "random-looks" else None if eye else torch.load(kept)
    for n in range(0, len(lives), at_once):
        for k, one in enumerate(live(m, ck["cfg"], eps, lives[n:n + at_once], n, eye or given[n:n + at_once])):
            tapes.append(one[4])
            yield n + k, m, *one[:4]
    if eye:
        torch.save(tapes, kept)


@torch.no_grad()
def carried(m, lived, size=2048):
    """What Mamba carries at every moment, once it has taken the percept in: the recurrent state of each layer, turned back to the moment's own angle (its keys are
    written at the angle of their time), at unit length, and all of them through one random projection; the address where its memory of situations asks, and the one
    where it keeps this moment. lived: the worlds' tokens and first frames, side by side."""
    B, L = sum(len(x) for x, _ in lived), max(x.shape[1] // 2 for x, _ in lived)
    x = torch.cat([torch.nn.functional.pad(x, (0, 0, 0, 2 * L - x.shape[1])) for x, _ in lived])
    first = torch.cat([torch.nn.functional.pad(f, (0, L - f.shape[1])) for _, f in lived])
    b, W = m.belief, x.shape[-1]
    carry, out = b.initial(B, DEV), torch.empty(B, L, size, dtype=torch.float16)
    n = carry[0].ssm[0].numel()
    P = torch.randn(len(b.mixers), n, size, device=DEV, generator=torch.Generator(DEV).manual_seed(0), dtype=torch.float16) / size ** .5
    given, asks, held = torch.empty(B, L, W), *(torch.empty(B, L, b.association.key.out_features) for _ in range(2))
    with torch.autocast("cuda", torch.bfloat16):
        for t in range(L):
            h, new, code = x[:, 2 * t:2 * t + 2].float(), [], 0.
            start = first[:, t]
            for i, (norm, mix) in enumerate(zip(b.norms, b.mixers)):
                if i == b.association.layer:
                    with torch.autocast("cuda", enabled=False):
                        n_ = b.association.norm(h.float())
                        asks[:, t], held[:, t] = b.association.query(n_[:, 0]).softmax(-1).cpu(), b.association.key(n_[:, 1]).softmax(-1).cpu()
                    h, table = b.association(h, carry[-1], start[:, None], torch.full_like(start[:, None], t == 0))
                was = type(carry[i])(*(torch.where(start.view(-1, *[1] * (z.dim() - 1)), 0., z) for z in vars(carry[i]).values()))
                seen, now = mix(norm(h[:, :1]), was, None, "contiguous")                       # the percept,
                did, then = mix(norm(h[:, 1:]), now, None, "contiguous")                       # then the command
                k = now.angle.shape[-1]
                a, s = now.ssm[..., :2 * k].unflatten(-1, (k, 2)), now.ssm
                cos, sin = now.angle.cos()[:, :, None], now.angle.sin()[:, :, None]
                s = torch.cat([torch.stack([a[..., 0] * cos + a[..., 1] * sin, a[..., 1] * cos - a[..., 0] * sin], -1).flatten(-2), s[..., 2 * k:]], -1).flatten(1).float()
                code = code + torch.nn.functional.normalize(s, dim=1).half() @ P[i]
                h = h + torch.cat([seen, did], 1)
                new.append(then)
            carry = (*new, table)
            out[:, t], given[:, t] = code.half().cpu(), b.final_norm(h[:, :1])[:, 0].float().cpu()
    ends = [L_ for x_, _ in lived for L_ in [x_.shape[1] // 2] * len(x_)]
    return [{"inner": out[i, :e].clone(), "asks": asks[i, :e].clone(), "held": held[i, :e].clone()} for i, e in enumerate(ends)], [given[i, :e] for i, e in enumerate(ends)]


def finish(m, out, lived):
    """The carried states are added, checked against the belief: the same Mamba, step by step."""
    codes, given = carried(m, lived)
    for x, code, b in zip(out, codes, given):
        x.update(code)
        off = float((b - x["belief"].float()).norm() / x["belief"].float().norm())
        assert off < .05, off
    print("step by step, the belief is off by", round(off, 4))
    return out


def follows(gain, xy, turn, state, end):
    """What followed each moment, over HORIZON steps or to the end of its life: reward, displacement, turn, change of state, and whether life ended.
    gain [T]: the reward that arrives with each moment; end [T]: the last moment of its life."""
    T = len(xy)
    to = np.minimum(np.arange(T) + HORIZON, end)
    total = np.r_[0., np.cumsum(gain)]
    out = np.concatenate([(total[to + 1] - total[np.arange(T) + 1])[:, None], xy[to] - xy, turn(to), state[to] - state, (np.arange(T) + HORIZON > end)[:, None]], 1)
    return out


def craftax(net, split):
    from saccade import data as D
    here = "artifacts/saccade_ap15/p1_world1/ckpt_10.pt"
    eps = [e for e in D.load_split(torch.load(ROOT / here, weights_only=False, map_location="cpu", mmap=True)["cfg"])[{"judge": "dev"}.get(split, split)] if e.store.endswith("persistent_v1")]
    lives, out, lived = D.worlds(eps), [], []
    for n, m, c, p, b, tokens in everyone(net, split, "craftax", here, eps, lives, 4):
        world = lives[n]
        lived.append(tokens)
        z = np.load(ROOT / eps[world[0]].store / f"labels/batch-{eps[world[0]].shard:06d}.npz")
        frames, acts = np.r_[0, np.cumsum(z["ep_T"] + 1)], np.r_[0, np.cumsum(z["ep_T"])]
        slot = [eps[i].slot for i in world]
        rows = np.concatenate([np.arange(frames[s], frames[s + 1]) for s in slot])
        act = np.concatenate([np.r_[z["t_action"][acts[s]:acts[s + 1]], -1] for s in slot]).astype(np.int64)
        gain = np.concatenate([np.r_[0., z["t_reward"][acts[s]:acts[s + 1]]] for s in slot])
        died = np.concatenate([np.r_[np.zeros(acts[s + 1] - acts[s]), z["t_terminated"][acts[s + 1] - 1]] for s in slot])
        end = np.repeat(np.cumsum(z["ep_T"][slot] + 1) - 1, z["ep_T"][slot] + 1)
        pos, view = z["s_pos"][rows].astype(np.float64), z["s_view"][rows].reshape(-1, 63)
        sensed = c["position"].cpu().numpy()
        assert np.array_equal(np.diff(sensed, axis=0), np.diff(pos, axis=0)) and np.array_equal(c["action"].cpu().numpy(), np.maximum(act, 0))
        assert np.allclose(c["reward"].cpu().numpy(), gain, atol=1e-6)
        near = [(z[f"s_{k}_m"][rows] & (np.abs(z[f"s_{k}_p"][rows] - pos[:, None]) <= (3, 4)).all(-1)).any(1) for k in ("zombies", "skeletons", "cows")]
        state = np.concatenate([z["s_body"][rows], z["s_inv"][rows], z["s_sleep"][rows][:, None], z["s_light"][rows][:, None], *(x[:, None] for x in near)], 1).astype(np.float64)
        after = follows(gain, pos, lambda to: np.zeros((len(to), 0)), state, end)
        after[(np.arange(len(rows)) + HORIZON > end) & (died[end] == 0)] = np.nan                    # the recording stopped there: what followed isn't known
        out.append(dict(sight=p[:, :63].half().cpu(), felt=p[:, 63:].flatten(1).half().cpu(), belief=b.half().cpu(), command=torch.from_numpy(act), xy=torch.from_numpy(pos).float(),
                        kind=torch.from_numpy(view.astype(np.int8)),
                        state=torch.from_numpy(state).float(), hidden=torch.from_numpy(z["s_ach"][rows]).float(), after=torch.from_numpy(after).float(),
                        light=torch.from_numpy(z["s_light"][rows]).float(), heading=torch.zeros(len(rows)), name=eps[world[0]].world,
                        glow=c["glow"].half().cpu(), gain=torch.from_numpy(gain).float(), end=torch.from_numpy(end).long()))
    return finish(m, out, lived)


def maze(net, split):
    from saccade import data as D
    here = "artifacts/saccade_ap1_maze/p1_world1/ckpt_10.pt"
    eps = D.load_split(torch.load(ROOT / here, weights_only=False, map_location="cpu", mmap=True)["cfg"])[{"judge": "probe"}.get(split, split)]
    facts = torch.load(Path.home() / ".cache/saccade_runs/20261224_maze_motor/facts.pt")
    out, lived = [], []
    for n, m, c, p, b, tokens in everyone(net, split, "maze", here, eps, [[i] for i in range(len(eps))], 8):
        lived.append(tokens)
        e, f = eps[n], D.episode_fields(eps[n])
        g, q = f["geometry"], {x: v.numpy() for x, v in facts[e.key].items()}
        T = len(g)
        goal, last = q["goal"][:T].astype(np.int64), np.minimum(np.arange(T), T - 2)
        known, shown = q["noticed"][last], q["shown"][last]
        state = np.concatenate([np.eye(6)[goal], shown[np.arange(T), goal][:, None], known[np.arange(T), goal][:, None]], 1).astype(np.float64)
        eye, motion = SP.eye(g).double().numpy(), SP.motion(g).double().numpy()
        v = SP.view(g)[:, 2, :3].double().numpy()                        # where the camera looks
        heading = np.arctan2(v[:, 1], v[:, 0])
        ahead = np.stack([np.cos(heading), np.sin(heading)], 1)
        turned = lambda to: np.stack([np.cos(heading[to] - heading), np.sin(heading[to] - heading)], 1)
        own = lambda d: np.stack([(d * ahead).sum(1), ahead[:, 0] * d[:, 1] - ahead[:, 1] * d[:, 0]], 1)
        after = follows(np.r_[0., f["rewards"].double().numpy()], eye[:, :2], turned, state[:, 6:7], np.full(T, T - 1))
        after[:, 1:3] = own(after[:, 1:3])
        after[np.arange(T) + HORIZON > T - 1] = np.nan
        assert np.allclose(c["felt"].cpu().numpy(), np.concatenate([motion, f["asked"].numpy()], 1), atol=1e-5)
        out.append(dict(sight=p.half().cpu(), felt=c["felt"].half().cpu(), belief=b.half().cpu(), command=torch.cat([f["actions_taken"].long(), torch.tensor([-1])]),
                        xy=torch.from_numpy(eye[:, :2]).float(), view=SP.view(g).clone(), point=SP.point(g).clone(), kind=torch.zeros(T, 81, dtype=torch.int8),
                        state=torch.from_numpy(state).float(), hidden=torch.from_numpy(known.astype(np.float64)).float(), after=torch.from_numpy(after).float(),
                        light=torch.ones(T), heading=torch.from_numpy(heading).float(), name=f"{f['size']}:{e.key}",
                        glow=c["glow"].half().cpu(), gain=torch.from_numpy(np.r_[0., f["rewards"].double().numpy()]).float(), end=torch.full((T,), T - 1)))
    return finish(m, out, lived)


def load(world, net, split):
    """The pasts, each with the geometry of its views (Craftax's follows from the place: seen from straight above)."""
    pasts = torch.load(OUT / f"{world}-{net}-{split}.pt")
    for x in pasts:
        if "view" not in x:
            g, n = torch.from_numpy(SP.grid(x["xy"].double().numpy())), x["kind"].shape[1]
            x["view"], x["point"] = SP.view(g).clone(), SP.point(g)[:, :n].clone()
    return pasts


if __name__ == "__main__":
    world, net, split = sys.argv[1:4]
    OUT.mkdir(parents=True, exist_ok=True)
    pasts = {"craftax": craftax, "maze": maze}[world](net, split)
    torch.save(pasts, OUT / f"{world}-{net}-{split}.pt")
    print(world, net, split, len(pasts), "pasts,", sum(len(x["xy"]) for x in pasts), "moments")
