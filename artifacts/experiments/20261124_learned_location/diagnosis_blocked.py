"""The blocked-move diagnosis (PLAN, "Amended 11-25 (later): the blocked-move diagnosis"). On the matched dream replay of
the frozen stage B checkpoint (motion_parity's harness: the same starts, commands, rendering noise and motion draws), at
every recorded movement command the simulator blocked, from the second dream step on:
- its cause, from the simulator's labels: asleep; a creature in the target cell; terrain (Codex's split);
- whether the dreamed view before the move shows the evidence the real view shows, read by the same S2 reader on both:
  the sleep flag for sleep, the target cell's kind for terrain and creatures;
- the motion model's probability of the blocked outcome, landing within tolerance of no motion, from the dreamed view
  and from the real view.
Arms: the recorded motion (the dream's pose is right) and the motion model's own samples.

    MAMBA_DETERMINISTIC=1 LOC_DEVICE=cuda JAX_PLATFORMS=cpu PYTHONPATH=$PWD .venv/bin/python -m \
        artifacts.experiments.20261124_learned_location.diagnosis_blocked
"""
from collections import defaultdict
import importlib, json

import numpy as np
import torch

MP = importlib.import_module("artifacts.experiments.20261124_learned_location.motion_parity")
W, L, DEV, HERE = MP.W, MP.L, MP.DEV, MP.HERE
S2 = W.S2
LABELS = dict(np.load(W.S.LABELS / "s0_dev_labels.npz"))
SO = np.r_[0, np.cumsum(LABELS["ep_T"] + 1)]
CMD = {1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}                 # Classic's commands as displacements (scoring only)
KR, KC = L.LM.KR[:L.LM.MAP].numpy(), L.LM.KC[:L.LM.MAP].numpy()
DEST = {a: int(np.flatnonzero((KR == d[0]) & (KC == d[1]))[0]) for a, d in CMD.items()}
MOBS = ("cows", "zombies", "skeletons")
ROWS = []


def cause(e, s, a):
    """Why the simulator blocked command a at state s of episode e (Codex's split)."""
    i = SO[e] + s
    if LABELS["s_sleep"][i]:
        return "asleep"
    tgt = LABELS["s_pos"][i] + np.array(CMD[a])
    for m in MOBS:
        if (LABELS[f"s_{m}_m"][i] & (LABELS[f"s_{m}_p"][i] == tgt).all(-1)).any():
            return "creature"
    return "terrain"


def read(R, p, v):
    """S2's readers on single views p [N, 81, 16], v [N, 8]: each map cell's kind [N, 63], the sleep flag [N]."""
    x = torch.cat([p[:, :63], v[:, None].expand(-1, 63, -1)], -1).reshape(-1, 24).half()
    kind = R["kind"](x)["kind"].argmax(1).reshape(len(p), 63)
    sleep = R["hud"](S2.hud_x(p, v).half())["sleep"].argmax(-1).bool()
    return kind, sleep


def factory(proto):
    def per_start(R):
        def hook(e, t, j, cmd, target, last_p, last_v, real_p, real_v, sl, bp=None, f_prev=None):
            if cmd not in CMD or j < 2 or bool(target.abs().sum()):
                return
            c, k = cause(e, t + j - 1, cmd), DEST[cmd]
            with torch.no_grad():
                kd, sd = read(R, last_p, last_v)
                kr, sr = read(R, real_p, real_v)
                a = torch.full((len(last_p),), cmd, device=DEV, dtype=torch.long)
                stay = lambda pp, vv, aa: L.box_logprob(*proto(pp, vv, aa), torch.zeros(len(aa), 2, device=DEV), L.WIDTH).exp()
                pd, pr = stay(last_p, last_v, a), float(stay(real_p, real_v, a[:1])[0])
                sb = (R["belief"](bp.half())["sleep"].argmax(-1).bool() if bp is not None   # the dream's belief after the
                      else torch.zeros(len(last_p), dtype=torch.bool, device=DEV))          # dreamed frame: asleep? (11-25)
                if f_prev is not None:                                   # the memory's best candidate for the target
                    cand = f_prev[:, k, 0]                               # cell: its stored token read for its kind
                    has = cand[:, 0] > 0
                    km = R["kind"](torch.cat([cand[:, 5:21], cand[:, 22:30]], -1).half())["kind"].argmax(1)
                else:
                    has = torch.zeros(len(last_p), dtype=torch.bool, device=DEV); km = torch.zeros(len(last_p), dtype=torch.long, device=DEV)
            for arm in ("oracle", "prototypes"):
                for b in range(sl[arm].start, sl[arm].stop):
                    present = bool(sd[b] == sr[0]) if c == "asleep" else bool(kd[b, k] == kr[0, k])
                    ROWS.append(dict(e=e, t=t, j=j, arm=arm, cause=c, present=present, p_dream=float(pd[b]), p_real=pr,
                                     real_shows=bool(sr[0]) if c == "asleep" else int(kr[0, k]),
                                     belief_asleep=bool(sb[b]), memory_has=bool(has[b]), memory_kind_right=bool(has[b] and km[b] == kr[0, k])))
        return hook
    return per_start


def summarise(rows):
    out = {}
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["cause"])].append(r)
    for (arm, c), rr in sorted(by.items()):
        pres = [r for r in rr if r["present"]]; absn = [r for r in rr if not r["present"]]
        m = lambda xs, k: float(np.mean([x[k] for x in xs])) if xs else None
        out[f"{arm}/{c}"] = {"blocked_steps": len(rr), "episodes": len({r["e"] for r in rr}), "evidence_drawn_share": len(pres) / len(rr),
                             "p_blocked_from_real_view": m(rr, "p_real"), "p_blocked_from_dream_view": m(rr, "p_dream"),
                             "p_blocked_from_dream_view_when_drawn": m(pres, "p_dream"),
                             "p_blocked_from_dream_view_when_not_drawn": m(absn, "p_dream"),
                             "p_blocked_from_real_view_same_rows_when_drawn": m(pres, "p_real")}
        if c == "asleep":
            out[f"{arm}/{c}"]["real_reader_shows_asleep_share"] = float(np.mean([r["real_shows"] for r in rr]))
            out[f"{arm}/{c}"]["belief_asleep_when_view_lost_it"] = m([dict(x=float(r["belief_asleep"])) for r in absn], "x")
            out[f"{arm}/{c}"]["belief_asleep_when_view_shows_it"] = m([dict(x=float(r["belief_asleep"])) for r in pres], "x")
        else:
            out[f"{arm}/{c}"]["memory_has_target"] = m([dict(x=float(r["memory_has"])) for r in rr], "x")
            out[f"{arm}/{c}"]["memory_kind_right"] = m([dict(x=float(r["memory_kind_right"])) for r in rr], "x")
    return out


if __name__ == "__main__":
    parts, proto, stats, ref = MP.models()
    MP.dream(parts, proto, ref, hook=factory(proto), rows_out="diagnosis_blocked_dream_rows.json")
    (HERE / "diagnosis_blocked_rows.json").write_text(json.dumps(ROWS) + "\n")
    res = summarise(ROWS)
    (HERE / "diagnosis_blocked.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1), flush=True)
