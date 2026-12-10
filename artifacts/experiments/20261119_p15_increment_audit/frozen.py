"""Run the P1.5 K4/K8 and reward-input checks on frozen, matched DEV histories."""
import contextlib
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from craftax.craftax_classic.constants import Achievement

from saccade import chooser as C, data as D, model as M, train as TR
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
P15 = HERE.parent / "20261116_p15"
CV = importlib.import_module("artifacts.experiments.20261106_determinant_curves.curves")
EV = importlib.import_module("artifacts.experiments.20261116_p15.evaluation")
SUB = importlib.import_module("artifacts.experiments.20261107_danger_adversarial.sleep").subset
DEV = S.DEV
CELLS = (68, 69, 70, 71)
K = 8
SEED = 61119
COHORT = dict(stone_1="stone_1", stone_2="stone_2", coal_1="coal_1",
              wood_unlock="wood_0", coal_unlock="coal_0", iron_unlock="iron_0")


def fit_readers(model, cfg):
    labels = dict(np.load(S.LABELS / "s0_train400_labels.npz"))
    offsets = np.r_[0, np.cumsum(labels["ep_T"] + 1)]
    held = np.repeat(np.arange(len(labels["ep_T"])) % 10 == 9, labels["ep_T"] + 1)
    features = []
    with torch.no_grad(), TR.autocast(DEV, cfg):
        for e in S.episodes(labels):
            frames = D.RP.episode_fields(e.shard, e.slot)["observations"]
            parts = []
            for x in frames.split(512):
                p, v = C.coarse(model.perception, x.to(DEV))
                parts.append(torch.cat([p[:, CELLS], v[:, None].expand(-1, len(CELLS), -1)], -1).float())
            features.append(torch.cat(parts))
    x = torch.cat(features)
    assert len(x) == offsets[-1]
    readers = {}
    for i, cell in enumerate(CELLS):
        y = torch.as_tensor(labels["s_inv"][:, CV.HUD[cell][1]].clip(0, 9), device=DEV).long()
        xt, xv, yt, yv = x[~held, i], x[held, i], y[~held], y[held]
        readers[cell], _ = S.fit(lambda idx, val: (xv if val else xt)[idx],
                                  lambda o, idx, val: F.cross_entropy(o["y"], (yv if val else yt)[idx]),
                                  len(yt), len(yv), {"y": 10}, 0)
    return readers


@contextlib.contextmanager
def capture():
    original = M.sample
    result = []

    def wrapped(den, shape, act, memory, fix, *args, **kwargs):
        original_step = den.step
        first_estimate = []

        def capture_first(*args, **kwargs):
            value = original_step(*args, **kwargs)
            if not first_estimate:
                first_estimate.append(value[0][0][:, 0].float())
            return value

        den.step = capture_first
        try:
            out = original(den, shape, act, memory, fix, *args, **kwargs)
        finally:
            den.step = original_step
        result.append((out, memory[1][:, 0], fix[:, 0], first_estimate[0]))
        return out

    M.sample = wrapped
    try:
        yield result
    finally:
        M.sample = original


def prepare_bank(labels, transitions):
    result = {}
    with np.load(P15 / "readings/consequences/curves/raw.npz") as data:
        j0, lab0 = data["mining/j"], data["mining/stratum"]
        _, first = np.unique(j0, return_index=True)
    j, lab = j0[first], lab0[first]
    rng = np.random.default_rng(SEED)
    for cohort, stratum in COHORT.items():
        item, n = stratum.split("_")
        cell = CV.MINING[item][2]
        col = CV.HUD[cell][1]
        m = (lab == stratum) & (transitions["true_inv"][j, col] == int(n) + 1)
        if cohort.endswith("_unlock"):
            ach = Achievement[f"COLLECT_{item.upper()}"].value
            m &= ~transitions["ach"][j, ach] & labels["s_ach"][transitions["g"][j] + 1, ach]
        eligible = j[m]
        result[cohort] = (np.sort(rng.choice(eligible, min(48, len(eligible)), replace=False)), cell, int(n))
    return result


def interval(diff, eps):
    _, group = np.unique(eps, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=diff)
    ix = np.random.default_rng(SEED).integers(len(counts), size=(3000, len(counts)))
    return [float(diff.mean()), *np.percentile(sums[ix].sum(1)/counts[ix].sum(1), [2.5, 97.5]).tolist()]


@torch.no_grad()
def sample(model, cfg, cached, labels, starts, cell, value, reader, steps, unlock):
    cfg = copy.deepcopy(cfg)
    cfg["edm"]["sampler"]["steps"] = steps
    rng = torch.Generator(device=DEV).manual_seed(4100 + SEED)
    pred = []
    check_scores = []
    result = {k: [] for k in ("projection", "first_move", "native", "real_digit", "previous_digit",
                              "real_digit_recognized", "previous_digit_recognized")}
    with capture() as captured:
        native = CV.IF.futures(model, cached, labels, starts, K, cfg, rng)
    for (p, g, v), history, fix, first in captured:
        elements = np.arange(len(p)) + len(pred)
        ids = native["tuple"][elements]
        rows = [starts[i] for i in ids]
        take = lambda key, dt: torch.stack([cached[e][key][t+dt] for e, t in rows]).to(DEV).float()
        prev, after, belief = take("p", -1), take("p", 0), take("bp", 0)
        p, g, v = p[:, 0].float(), g[:, 0].float(), v[:, 0].float()
        def read(tokens):
            return reader(torch.cat([tokens[:, cell], v], -1))["y"].argmax(-1)

        digit = read(p)
        pred += digit.cpu().tolist()
        for a, dt, wanted in [(prev, -1, value), (after, 0, value+1)]:
            clean = reader(torch.cat([a[:, cell], take("v", dt)], -1))["y"].argmax(-1)
            assert float((clean == wanted).float().mean()) >= 0.99
        change = after[:,cell] - prev[:,cell]
        def displacement(tokens):
            return ((tokens[:,cell] - prev[:,cell])*change).sum(-1)/change.square().sum(-1).clamp_min(1e-8)

        coeff = displacement(p)
        result["projection"].extend((coeff >= 0.5).cpu().numpy())
        result["first_move"].extend(displacement(first).cpu().numpy())
        if unlock:
            def head(tokens):
                with TR.autocast(DEV, cfg):
                    reads = S.history(model, tokens, state=history)[0]
                    h = model.outcome.features(belief, S.embed(model, M.Percept(tokens,g,v,fix), reads)).float()
                    return (model.outcome.bin_logp(h).exp() * (model.outcome.bin_value > .5)).sum(-1).cpu().numpy()
            original = head(p)
            check_scores.append(float(np.max(np.abs(original-native["gen_unlock_p"][elements]))))
            result["native"].extend(original)
            for k, a, intended in (("real_digit", after, value + 1), ("previous_digit", prev, value)):
                changed = p.clone()
                changed[:,cell] = a[:,cell]
                result[k].extend(head(changed))
                result[f"{k}_recognized"].extend((read(changed) == intended).cpu().numpy())
    if check_scores:
        assert max(check_scores) < 1e-5, max(check_scores)
    result["digits"] = np.asarray(pred).reshape(len(starts), K)
    result["head_replay_max_error"] = max(check_scores, default=0.)
    for key in ("projection", "first_move", "native", "real_digit", "previous_digit", "real_digit_recognized",
                "previous_digit_recognized"):
        result[key] = np.asarray(result[key]).reshape(len(starts), K) if result[key] else None
    return result


def main():
    ckpt = P15 / "run/ckpt_10.pt"
    model, cfg = CV.IF.load(ckpt)
    model.requires_grad_(False)
    EV.guard()
    readers = fit_readers(model, cfg)
    print("readers ready", flush=True)
    labels = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    T = CV.transitions(labels)
    bank = prepare_bank(labels, T)
    episodes = sorted({int(T["ep"][j]) for js,*_ in bank.values() for j in js})
    local = {e:i for i,e in enumerate(episodes)}
    sub = SUB(labels, episodes)
    encoded = S.encode(model, sub, cfg)
    result = {"checkpoint_sha256": TR.file_sha256(ckpt), "cohorts": {}}
    for name, (js, cell, value) in bank.items():
        eps = T["ep"][js]
        starts = [(local[int(e)], int(t)) for e,t in zip(eps, T["t"][js])]
        a,b = [sample(model, cfg, encoded, sub, starts, cell, value, readers[cell], k,
                      name.endswith("_unlock") and k == 4) for k in (4,8)]
        digits = [x["digits"] == value+1 for x in (a,b)]
        ri = {"j": js.tolist(), "histories": len(js), "draws_per_history": K,
              "digit_k4": float(digits[0].mean()), "digit_k8": float(digits[1].mean()),
              "digit_k8_minus_k4_delta_ci95": interval(digits[1].mean(1)-digits[0].mean(1),eps),
              "projection_k4": float(a["projection"].mean()), "projection_k8": float(b["projection"].mean()),
              "first_move_k4":float(a["first_move"].mean()), "first_move_k8":float(b["first_move"].mean()),
              "projection_k8_minus_k4_delta_ci95": interval(b["projection"].mean(1)-a["projection"].mean(1),eps)}
        if a["native"] is not None:
            for tag, m in (("copied",a["digits"]==value),("correct",a["digits"]==value+1)):
                ri[tag] = {"draws":int(m.sum()), **{name:float(x[m].mean()) if m.any() else None
                          for name,x in ((k,a[k]) for k in ("native","real_digit","previous_digit",
                                                          "real_digit_recognized","previous_digit_recognized"))}}
                if m.any():
                    ri[tag]["real_minus_sham_delta_ci95"] = interval(
                        (a["real_digit"]-a["previous_digit"])[m], np.broadcast_to(eps[:,None], m.shape)[m])
            ri["head_replay_max_error"] = a["head_replay_max_error"]
        result["cohorts"][name] = ri
        (HERE / "FROZEN.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(name, json.dumps({k:v for k,v in ri.items() if k!="j"}), flush=True)

if __name__ == "__main__":
    main()
