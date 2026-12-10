"""Run the existing shared gaze read and predictive-credit targets on CPU."""

import argparse
import hashlib
import importlib
import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_credit as G, gaze_rollout as E, model as M, train as T
from artifacts.pacman_display.world import load_world


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = Path(os.environ.get("SACCADE_PACMAN_EYE_OUT", HERE / "run"))
NATIVE = ROOT / "20261204_ap1_pacman_v2" / "run" / "world" / "ckpt_10.pt"
SEALED = ROOT / "20261205_pacman_v3_data" / "run" / "sealed_dev_panel.json"
REF = ROOT / "20261203_predictive_look" / "run" / "head_120501.pt"
CONSERVATIVE = ROOT / "20261205_eye_release" / "run" / "candidate.pt"
LONG = ROOT / "20261205_eye_long" / "run" / "dense_700.pt"
PAST = 48


def panel(cfg, split, count):
    rng = np.random.default_rng({"train": 120632, "cal": 120633, "dev": 120634}[split])
    data = D.load_split(cfg)
    key = "monitor" if split == "cal" else split
    eligible = [e for e in data[key] if e.T > 110]
    if split == "dev" and SEALED.exists():
        locked = {a["key"] for a in json.loads(SEALED.read_text())["trials"]}
        eligible = [e for e in eligible if e.key not in locked]
    # The same generic outcome sampling works with signed rewards, positive rewards, or no terminal events.
    roles = ("ordinary", "changed_reward", "uncommon_reward", "terminal") if split == "dev" else ("ordinary", "changed_reward", "uncommon_reward")
    selected = []
    step = 0
    for i in rng.permutation(len(eligible)):
        ep = eligible[i]
        fields = D.episode_fields(ep)
        y = fields["rewards"].numpy()
        terminated = fields["terminated"].numpy()
        candidates = np.arange(PAST + 8, ep.T)
        want = roles[step % len(roles)]
        if want == "changed_reward":
            pool = candidates[y[candidates] != 0]
        elif want == "uncommon_reward":
            positive = np.abs(y[candidates])
            mass = positive[positive > 0]
            if not len(mass):
                continue
            cutoff = np.quantile(mass, .9)
            pool = candidates[(positive >= cutoff) & (positive > np.median(mass))]
        elif want == "terminal":
            pool = candidates[terminated[candidates]]
        else:
            pool = candidates
        if not len(pool):
            continue
        t = int(rng.choice(pool))
        selected.append((ep, t, want))
        step += 1
        if len(selected) == count:
            break
    return selected


def load_head(path, fallback_temp=.125):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = E.Head(len(ck["mean"])).eval().requires_grad_(False)
    net.load_state_dict(ck["head"])
    temp = ck.get("select", {}).get("joint", {}).get("temp", fallback_temp)
    return net, ck["mean"].float(), ck["std"].float().clamp_min(1e-6), float(temp)


def probs(head, x, learned_fraction=.8):
    net, mean, std, temp = head
    return E.probabilities(net, x, mean, std, temp, learned_fraction)


def features(den, p, v, ri, code, prev_action, b):
    base = E.physical_base(den, p, v, ri, code, prev_action)
    i = torch.arange(M.N)
    angle = torch.cat(((i % M.GRID)[:, None] * den.f_space, (i // M.GRID)[:, None] * den.f_space), -1)
    angle = torch.cat((angle, angle.new_zeros((1 + den.K, angle.shape[-1]))), 0)[None, None, None]
    tokens = E.current_tokens(den, base, b, (angle.cos(), angle.sin()))
    return E.take_windows(tokens, C.WIN)


@torch.inference_mode()
def prepare(model, cfg, rows, seed, extra=0):
    if any(t<PAST or t+extra+1>ep.T for ep,t,_ in rows):
        raise ValueError("Eye probe requires the full factual prefix and its next target")
    rng = np.random.default_rng(seed)
    frames = PAST + 2 + extra
    fix = D.fixation_prior(rng, (len(rows), frames))
    episodes = [row[0] for row in rows]
    timeline = [[(i, i + 1, t + x - PAST, *fix[i, x]) for x in range(frames)] for i, (_, t, _) in enumerate(rows)]
    data = T.tensors(D.gather(episodes, timeline), torch.device("cpu"))
    z = data["frames"]
    f = data["fixation"]
    coarse, v = model.perception.periphery(z)
    # The 96x96 Pac-Man crop is much larger than Craftax. Bound temporary CPU activation size.
    parts = [model.perception.sharp(M.crop(a, b)) for a, b in zip(z.flatten(0, 1).split(12), f.flatten(0, 1).split(12))]
    g = torch.cat(parts).unflatten(0, z.shape[:2])
    obs = M.Percept(coarse, g, v, f)
    first = data["first"]
    raw = model.record.zero(len(rows))
    ri, rs = model.record.scan(model.record.input(*obs.parts()[:2], f), first, raw)
    tau = cfg["edm"]["shortcut"]["context_signal"] / model.denoiser.k_max
    gen = torch.Generator().manual_seed(seed + 1)
    noisy = M.context_noise(obs.parts(), tau, gen)
    if cfg["record"].get("noisy_denoiser"):
        ri, _ = model.record.scan(model.record.input(*noisy[:2], f), first, raw)
    embeds = model.belief.percept_embed(obs, rs)
    tokens = model.belief.tokens(embeds, *(data[k] for k in ("reward", "terminated", "action")))
    y, carry = model.belief(tokens[:, :PAST * 2], model.belief.initial(len(rows)))
    predicted = torch.cat((torch.zeros_like(y[:, :1]), y[:, 1::2]), 1)
    memory = model.belief.memory(predicted)
    den = model.denoiser
    code = M.shortcut_code(cfg["edm"]["shortcut"]["context_signal"], den.k_max.bit_length() - 1, den.k_max)
    past = slice(PAST - 8, PAST)
    cached = G.prefix_cache(den, tuple(a[:, past] for a in noisy), torch.full((len(rows), 8), code), data["prev_action"][:, past],
                            (memory[:, past], ri[:, past]), f[:, past], None)
    t = torch.full((len(rows),), PAST)
    before = slice(PAST, PAST + 1)
    p0, _, v0 = (k[:, before] for k in noisy)
    source = (p0, (1 - tau) * torch.randn(g[:, before].shape, generator=gen), v0)
    q = features(den, p0, v0, ri[:, before], torch.full((len(rows), 1), code), data["prev_action"][:, before], memory[:, before])
    g_future = torch.randn(g[:, PAST + 1:PAST + 2].shape, generator=gen)
    future = noisy[0][:, PAST + 1:PAST + 2], g_future, noisy[2][:, PAST + 1:PAST + 2]
    return dict(obs=obs,data=data,ri=ri,rs=rs,t=t,inputs=source,mem=(memory[:, before], ri[:, before]),
                cache=cached, carry=carry, future=future, feature=q, history=noisy,
                belief=predicted[:, PAST:PAST + 1])


@torch.inference_mode()
def reward_matrix(model, state, windows):
    rows = torch.arange(len(windows)); t = state["t"]
    result = []
    data, obs = state["data"], state["obs"]
    for arm in windows.split(4, dim=1):
        n = arm.shape[1]
        r, k = rows.repeat_interleave(n), t.repeat_interleave(n)
        f = C.CENTRES[arm.flatten()]
        crop = model.perception.sharp(M.crop(data["frames"][r, k], f))
        embed = model.belief.percept_embed(M.Percept(obs.p[r, k], crop, obs.v[r, k], f), state["rs"][r, k])
        tok = model.belief.tokens(embed[:, None], *(data[name][r, k, None] for name in ("reward", "terminated", "action")))
        y, _ = model.belief(tok, M.carry_rows(state["carry"], r))
        h = model.outcome.features(y[:, 1], None)
        observed = data["reward"][r, k + 1]
        reward = model.outcome.reward_logp(h, observed)
        logit = model.outcome.cont_logit(h, observed).float()
        alive = ~data["terminated"][r, k + 1]
        continuation = torch.nn.functional.logsigmoid(torch.where(alive, logit, -logit))
        result.append(torch.stack((reward, continuation), -1).reshape(len(rows), n, 2))
    return torch.cat(result, 1)


@torch.inference_mode()
def visuals(model, cfg, state, windows, probe, seed):
    args = model, cfg, state["obs"], state["data"], state["ri"], state["rs"], torch.arange(len(windows)), state["t"]
    params = probe, seed, state["inputs"], state["mem"], state["cache"], state["carry"]
    res = [G.scores(*args, w, *params, future=state["future"]) for w in windows.split(4, dim=1)]
    return torch.cat(res, dim=1)


def collection(args):
    torch.set_num_threads(args.threads)
    model, cfg = load_world(args.checkpoint, torch.device("cpu"))
    rows = panel(cfg, args.split, args.count + args.skip)[args.skip:]
    out = defaultdict(list)
    rng = np.random.default_rng(120635)
    clock = perf_counter()
    reuse = None
    if getattr(args, "reuse_labels", False):
        reuse = importlib.import_module("artifacts.experiments.20261206_saccade_cpu_cost.optim").reuse_labels
    for start in range(0,len(rows), args.batch):
        batch = rows[start:start + args.batch]
        state = prepare(model, cfg, batch, 120636 + start)
        all_windows = torch.arange(49).expand(len(batch), -1)
        look = all_windows.clone() if args.visual == 49 else torch.from_numpy(np.stack([rng.permutation(49)[:args.visual] for _ in batch]))
        probe = torch.tensor(rng.integers(49, size=len(batch)))
        begin = perf_counter()
        if reuse is None:
            reward = reward_matrix(model, state, all_windows)
            mid = perf_counter()
            visual = visuals(model, cfg, state, look, probe, 120637+start)
            end = perf_counter()
            # Sparse looks use a different Mamba batch packing from the all-look reference.
            error = float((visual[..., 0] - reward[..., 0].gather(1, look)).abs().max())
            assert error < (5e-5 if args.visual == 49 else .01), error
            visual = visual[..., 1]
        else:
            reward, visual = reuse(model,cfg,state,look,probe,batch=8 if args.visual==4 else 4,
                                   share_current=args.visual>=16)
            mid = end = perf_counter()
            error = None
            if start==0:
                original_reward=reward_matrix(model, state, all_windows)
                original_visual=visuals(model, cfg, state, look, probe, 120637+start)[...,1]
                error=float((reward-original_reward).abs().max())
                torch.testing.assert_close(reward,original_reward,atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(visual,original_visual,atol=2e-5,rtol=2e-5)
        out["reward_crosscheck_max"].append(error)
        out["x"].append(state["feature"].half())
        out["rw"].append(reward)
        out["windows"].append(look)
        out["visual"].append(visual)
        out["target_reward"].append(state["data"]["reward"][:, PAST+1])
        out["reward_seconds"].append(mid-begin)
        out["visual_seconds"].append(end-mid)
        out["position"].extend([(x.key,int(t),kind) for x,t,kind in batch])
        if start==0 or start % 16==0 or start+args.batch>=len(rows):
            print(args.split, start+len(batch), "/", len(rows), "elapsed_s", round(end-clock,1), flush=True)
    result={**out, **{k:torch.cat(out[k]) for k in ("x","rw","windows","visual","target_reward")}}
    result["world_sha256"] = T.file_sha256(args.checkpoint)
    result["combined_label_timing"] = reuse is not None
    RUN.mkdir(parents=True, exist_ok=True)
    dest=RUN/f"{args.name or args.split}.pt"
    temporary=dest.with_suffix(".part")
    torch.save(result,temporary)
    temporary.replace(dest)
    print(dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("train","cal","dev"))
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--skip",type=int,default=0)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--visual",type=int,default=4)
    p.add_argument("--checkpoint",type=Path,default=NATIVE)
    p.add_argument("--name")
    p.add_argument("--reuse-labels", action="store_true", help="Reuse all-look sharp encodings and beliefs for the visual branches")
    collection(p.parse_args())
