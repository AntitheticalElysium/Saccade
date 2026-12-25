"""PLAN.md: AP1 world 1's forecast-mode reward and continuation on every transition of the 1,009 held-out DEV games
(native GPU recurrence, untouched histories; Codex's binding.replay loop without edits), then the readings against
Codex's achievement ledger.

    PYTHONPATH=. MAMBA_DETERMINISTIC=1 python measure.py run [--smoke]
    python measure.py summary | threats | span 64
    PYTHONPATH=. MAMBA_DETERMINISTIC=1 python measure.py run --reset 64
"""

import json
import sys
import time
from importlib import import_module
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
LEDGER = HERE.parent / "20261217_memory_in_action/run/ledger.npz"
NAMES = ['COLLECT_WOOD', 'PLACE_TABLE', 'EAT_COW', 'COLLECT_SAPLING', 'COLLECT_DRINK', 'MAKE_WOOD_PICKAXE',
         'MAKE_WOOD_SWORD', 'PLACE_PLANT', 'DEFEAT_ZOMBIE', 'COLLECT_STONE', 'PLACE_STONE', 'EAT_PLANT',
         'DEFEAT_SKELETON', 'MAKE_STONE_PICKAXE', 'MAKE_STONE_SWORD', 'WAKE_UP', 'PLACE_FURNACE', 'COLLECT_COAL',
         'COLLECT_IRON', 'COLLECT_DIAMOND', 'MAKE_IRON_PICKAXE', 'MAKE_IRON_SWORD']     # craftax_classic Achievement order
AGES = [(1, 16), (17, 64), (65, 256), (257, 10**6)]
TIMES = [(0, 199), (200, 499), (500, 10**6)]


@torch.no_grad()
def run(smoke=False, reset=0):
    OLD = import_module("artifacts.experiments.20261216_prospective_choice.lab")
    D, S, T = OLD.D, OLD.S, OLD.T
    dev = "cuda"
    m, cfg, _ = OLD.make(dev)
    belief = m.belief
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    ep = S.episodes(L)
    offsets = D.frame_offsets(ep)
    tape = np.load(OLD.W / "s1/results.samples.npz")["gaze_history"]
    n_t = L["ep_T"].astype(int)
    off = np.r_[0, n_t.cumsum()[:-1]]
    logp, large, mean, cont = (np.full(n_t.sum(), np.nan, np.float32) for _ in range(4))
    order = np.argsort(n_t, kind="stable")
    groups = [order[k:k + 16] for k in range(0, len(order), 16)][:2 if smoke else None]
    tic = time.time()
    for gi, es in enumerate(groups):
        n = len(es)
        carry = belief.initial(n, dev)
        record = m.record.zero(n, dev)
        for left in range(0, n_t[es].max(), 32):
            if reset and left and left % reset == 0:                     # span-limited Mamba: back to its initial state
                carry = belief.initial(n, dev)
            ticks = np.arange(left, left + 32)
            recs = [[(int(e), a + 1, int(t), *tape[offsets[e] + t]) if t < n_t[e] else None for t in ticks]
                    for a, e in enumerate(es)]
            c = T.tensors(D.gather(ep, recs, sensor=cfg["memory"]["sensor"]), dev)
            obs = m.perception(c["frames"], c["fixation"])
            _, rs = m.record.scan(obs.p, c["first"], record)
            record = rs[:, -1].clone()
            emb = belief.percept_embed(obs, rs)
            y, carry = belief(belief.tokens(emb, c["reward"], c["terminated"], c["action"]), carry)
            h = m.outcome.features(y[:, 1::2], None)                     # belief after action t, before frame t + 1
            lp = m.outcome.bin_logp(h)
            for a, e in enumerate(es):
                k = ticks[ticks < n_t[e]]
                if not len(k):
                    continue
                j = k - left
                idx = off[e] + k
                r = torch.as_tensor(L["t_reward"][idx], device=dev)
                term = torch.as_tensor(L["t_terminated"][idx], device=dev)
                p = lp[a, j].exp()
                logp[idx] = lp[a, j].gather(-1, m.outcome.bin_of(r)[:, None])[:, 0].cpu().numpy()
                large[idx] = p[:, m.outcome.bin_value >= 0.5].sum(-1).cpu().numpy()
                mean[idx] = (p * m.outcome.bin_value).sum(-1).cpu().numpy()
                cont[idx] = F.binary_cross_entropy_with_logits(m.outcome.cont_logit(h[a, j], r).float(), (~term).float(),
                                                               reduction="none").cpu().numpy()
        print(gi + 1, len(groups), int(n_t[es].max()), round(time.time() - tic, 1), flush=True)
    RUN.mkdir(exist_ok=True)
    if not smoke:
        assert np.isfinite(logp).all() and np.isfinite(cont).all()
    name = "smoke" if smoke else f"forecast_reset{reset}" if reset else "forecast"
    np.savez(RUN / f"{name}.npz", logp=logp, large=large, mean=mean, cont=cont)


def boot(x, g, n=10000, seed=0):
    u, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, x, len(u)), np.bincount(inv, None, len(u))
    pick = np.random.default_rng(seed).integers(len(u), size=(n, len(u)))
    r = s[pick].sum(1) / c[pick].sum(1)
    return [float(x.mean()), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975)), int(len(x))]


def summary():
    from saccade.eval import s1 as S
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    z = np.load(RUN / "forecast.npz")
    fired = np.load(LEDGER)["fired"].astype(bool)
    n_t = L["ep_T"].astype(int)
    st = np.r_[0, (n_t + 1).cumsum()[:-1]]
    game = np.repeat(np.arange(len(n_t)), n_t)
    t = np.concatenate([np.arange(n) for n in n_t])
    had = np.concatenate([L["s_ach"][s:s + n].astype(bool) for s, n in zip(st, n_t)])      # flags before transition
    paid_at = np.full((len(t), 22), -1)
    for e, (s, n) in enumerate(zip(st, n_t)):
        first = np.argmax(L["s_ach"][s + 1:s + n + 1].astype(bool), 0)                       # transition that paid it
        ever = L["s_ach"][s + n].astype(bool)
        paid_at[game == e] = np.where(ever, first, -1)[None]
    first_pay, repeat = fired & ~had, fired & had
    r = L["t_reward"]
    cls = np.where(first_pay.any(1), 0, np.where(repeat.any(1), 1, np.where(np.abs(r) > 1e-6, 2, 3)))
    age = np.where(repeat, t[:, None] - paid_at, 10**9).min(1)
    kind = np.where(cls == 0, np.argmax(first_pay, 1), np.where(cls == 1, np.argmax(repeat & (age[:, None] == t[:, None] - paid_at), 1), -1))
    nll, large, cont = -z["logp"], z["large"], z["cont"]
    res = {"transitions": int(len(t)), "games": int(len(n_t)), "reward_nll_total": float(nll.sum()),
           "classes": {}, "repeat_by_age": {}, "repeat_by_age_and_time": {}, "first_by_time": {}, "by_type": {}}
    for c, name in enumerate(["first_payment", "repeat", "other_reward", "quiet"]):
        s = cls == c
        res["classes"][name] = {"transitions": int(s.sum()), "nll_share": float(nll[s].sum() / nll.sum()),
                                "nll_mean": float(nll[s].mean()), "p_large": boot(large[s], game[s])}
    for lo, hi in AGES:
        s = (cls == 1) & (age >= lo) & (age <= hi)
        res["repeat_by_age"][f"{lo}-{hi}"] = {"p_large": boot(large[s], game[s]), "nll_share": float(nll[s].sum() / nll.sum())}
        for a, b in TIMES:
            u = s & (t >= a) & (t <= b)
            if u.sum() >= 30:
                res["repeat_by_age_and_time"][f"age {lo}-{hi} / t {a}-{b}"] = boot(large[u], game[u])
    for a, b in TIMES:
        s = (cls == 0) & (t >= a) & (t <= b)
        res["first_by_time"][f"{a}-{b}"] = boot(large[s], game[s])
    for k, name in enumerate(NAMES):
        f, rp = (cls == 0) & (kind == k), (cls == 1) & (kind == k)
        if rp.sum() < 30:
            continue
        res["by_type"][name] = {"first": boot(large[f], game[f]) if f.sum() else None,
                                "repeat_nll_share": float(nll[rp].sum() / nll.sum()),
                                **{f"repeat {lo}-{hi}": boot(large[rp & (age >= lo) & (age <= hi)], game[rp & (age >= lo) & (age <= hi)])
                                   for lo, hi in AGES if (rp & (age >= lo) & (age <= hi)).sum() >= 30}}
    term = L["t_terminated"].astype(bool)
    res["continuation"] = {"bce_total": float(cont.sum()), "death_share": float(cont[term].sum() / cont.sum()),
                           "deaths": int(term.sum()), "p_survive_at_death": float(np.exp(-cont[term]).mean()),
                           "p_survive_elsewhere": float(np.exp(-cont[~term]).mean())}
    # Bounds on what any memory could remove. Repeats: the large-reward mass, -log(1 - p). First payments late in a game
    # (t >= 100): their -log p in excess of the same type's early mean (a time proxy for "already paid" would fail there;
    # situations also differ late, so this is an upper bound).
    rep = cls == 1
    res["repeat_memory_share"] = float(-np.log1p(-np.clip(large[rep], 0, 1 - 1e-6)).sum() / nll.sum())
    x = -np.log(np.clip(large, 1e-6, 1))
    early_all = x[(cls == 0) & (t < 100)].mean()
    exc, res["first_by_type_and_time"] = 0.0, {}
    for k, name in enumerate(NAMES):
        e, late = (cls == 0) & (kind == k) & (t < 100), (cls == 0) & (kind == k) & (t >= 100)
        exc += float((x[late] - (x[e].mean() if e.sum() >= 15 else early_all)).sum())
        res["first_by_type_and_time"][name] = {f"t {a}-{b}": boot(large[u], game[u]) for a, b in [(0, 99), (100, 199), (200, 399)]
                                               if (u := (cls == 0) & (kind == k) & (t >= a) & (t <= b)).sum() >= 15}
    res["late_first_excess_share"] = exc / float(nll.sum())
    oth = cls == 2
    res["other_reward_split"] = {"damage_share": float(nll[oth & (r < 0)].sum() / nll.sum()),
                                 "gain_share": float(nll[oth & (r > 0)].sum() / nll.sum())}
    (HERE / "reward_memory.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def labels():
    from saccade.eval import s1 as S
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    n_t = L["ep_T"].astype(int)
    st = np.r_[0, (n_t + 1).cumsum()[:-1]]
    return L, n_t, st, np.concatenate([np.arange(s, s + n) for s, n in zip(st, n_t)]), np.concatenate([np.arange(n) for n in n_t])


def threats():
    """Damage and deaths by cause, sleep and night; the attacking zombie's visibility in the 8 steps before (view = 7 x 9
    around the player, craftax_classic OBS_DIM; slot followed while its mask holds)."""
    L, n_t, st, tr, t = labels()
    z = np.load(RUN / "forecast.npz")
    nll, cont = -z["logp"], z["cont"]
    hp = L["s_body"][:, 0].astype(int)
    dmg = hp[tr + 1] < hp[tr]
    term = L["t_terminated"].astype(bool)
    sleep, night = L["s_sleep"][tr].astype(bool), L["s_light"][tr] < 0.5
    hit = (L["s_zombies_cd"][tr + 1] == 5) & L["s_zombies_m"][tr + 1].astype(bool)      # cooldown resets to 5 on attack
    cause = np.where(hit.any(1), "zombie", np.where(hp[tr + 1] - hp[tr] <= -2, "arrow_or_other", "starvation"))
    res = {"damage": int(dmg.sum()), "deaths": int(term.sum()), "causes": {},
           "deaths_asleep": float(sleep[term].mean()), "deaths_night": float(night[term].mean()),
           "cont_share_deaths": {"asleep": float(cont[term & sleep].sum() / cont.sum()),
                                 "awake_night": float(cont[term & ~sleep & night].sum() / cont.sum()),
                                 "awake_day": float(cont[term & ~sleep & ~night].sum() / cont.sum())}}
    for c in ("zombie", "arrow_or_other", "starvation"):
        s = dmg & (cause == c)
        res["causes"][c] = {"events": int(s.sum()), "reward_nll_share": float(nll[s].sum() / nll.sum()),
                            "asleep": float(sleep[s].mean()), "night": float(night[s].mean()), "deaths": int((s & term).sum())}
    pos, zp, zm = L["s_pos"], L["s_zombies_p"], L["s_zombies_m"].astype(bool)
    seen, out = [], []
    for i in np.flatnonzero(dmg & (cause == "zombie")):
        k, s0, e0 = np.flatnonzero(hit[i])[0], tr[i], tr[i] - t[i]
        h = []
        for j in range(9):
            if s0 - j < e0 or not zm[s0 - j, k]:
                break
            d = np.abs(zp[s0 - j, k] - pos[s0 - j])
            h.append(bool(d[0] <= 3 and d[1] <= 4))
        seen.append(h[0] if h else False)
        out.append(sum(not v for v in h[1:]))
    out = np.array(out)
    res["zombie_attacker"] = {"in_view_at_attack": float(np.mean(seen)), "out_of_view_some_prior_8": float((out >= 1).mean()),
                              "out_of_view_all_prior_8": float((out >= 8).mean())}
    (HERE / "threats.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def span(reset):
    """PLAN follow-up: the span-limited replay against the intact one."""
    L, n_t, st, tr, t = labels()
    a, b = np.load(RUN / "forecast.npz"), np.load(RUN / f"forecast_reset{reset}.npz")
    fired = np.load(LEDGER)["fired"].astype(bool)
    game = np.repeat(np.arange(len(n_t)), n_t)
    had = L["s_ach"][tr].astype(bool)
    paid_at = np.full((len(t), 22), -1)
    for e, (s, n) in enumerate(zip(st, n_t)):
        ever = L["s_ach"][s + n].astype(bool)
        paid_at[game == e] = np.where(ever, np.argmax(L["s_ach"][s + 1:s + n + 1].astype(bool), 0), -1)[None]
    first_pay, repeat = fired & ~had, fired & had
    cls = np.where(first_pay.any(1), 0, np.where(repeat.any(1), 1, 2))
    since = t % reset                                                    # steps since the last reset (reset at multiples)
    last = t - since
    latest = np.where(repeat, paid_at, -1).max(1)                        # the most recent repeated payment
    before = (cls == 1) & (latest < last) & (t >= reset)                 # its payment preceded the last reset
    after = (cls == 1) & (latest >= last) & (t >= reset)
    res = {"reset": reset, "reward_nll": {"intact": float(-a["logp"].sum()), "reset": float(-b["logp"].sum())},
           "cont_bce": {"intact": float(a["cont"].sum()), "reset": float(b["cont"].sum())}, "by_time_since_reset": {}}
    for lo in range(0, reset, 16):
        w = (since >= lo) & (since < lo + 16)
        row = {}
        for name, s in (("paid_before_reset", before & w), ("paid_after_reset", after & w),
                        ("first_payment", (cls == 0) & (t >= reset) & w)):
            if s.sum() >= 30:
                row[name] = {"intact": boot(a["large"][s], game[s]), "reset": boot(b["large"][s], game[s])}
        res["by_time_since_reset"][f"{lo}-{lo + 15}"] = row
    s = before
    res["paid_before_reset_all"] = {"intact": boot(a["large"][s], game[s]), "reset": boot(b["large"][s], game[s]),
                                    "nll_added_share": float((-b["logp"][s] + a["logp"][s]).sum() / -a["logp"].sum())}
    kind = np.argmax(repeat & (paid_at == latest[:, None]), 1)
    fk = np.argmax(first_pay, 1)
    res["paid_before_reset_by_type"] = {NAMES[k]: {"cases": int((before & (kind == k)).sum()),
                                                   "intact": float(a["large"][before & (kind == k)].mean()),
                                                   "reset": float(b["large"][before & (kind == k)].mean()),
                                                   "first_payment_intact": float(a["large"][(cls == 0) & (fk == k)].mean())}
                                        for k in range(22) if (before & (kind == k)).sum() >= 50}
    na, nb = -a["logp"], -b["logp"]
    res["added_reward_nll_share_by_class"] = {nm: float((nb - na)[cls == c].sum() / na.sum())
                                              for c, nm in enumerate(["first_payment", "repeat", "other"])}
    res["added_reward_nll_share_by_time_since_reset"] = [float((nb - na)[(t >= reset) & (since >= lo) & (since < lo + 8)].sum() / na.sum())
                                                         for lo in range(0, reset, 8)]
    (HERE / f"span{reset}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run("--smoke" in sys.argv, int(sys.argv[sys.argv.index("--reset") + 1]) if "--reset" in sys.argv else 0)
    elif sys.argv[1] == "threats":
        print(json.dumps(threats(), indent=1))
    elif sys.argv[1] == "span":
        print(json.dumps(span(int(sys.argv[2])), indent=1))
    else:
        print(json.dumps(summary(), indent=1))
