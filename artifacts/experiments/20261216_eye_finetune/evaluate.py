"""Readings for the eye fine-tune (PLAN.md), on the GPU after the arms.

1. retrospective: the canonical release procedure (candidate and served head on the current world, against uniform and
   each other) replayed at checkpoints 2-10 of AP1 world 1. The candidate-against-uniform readings must reproduce the
   logged ones (parity), and the new rule's decision is set beside the logged one.
2. arms: the arms' checkpoint-7 candidates on the ORIGINAL checkpoint-7 world (one common world), against uniform and
   the served v3521, then against the original candidate v4146 (the control, by the user's call 12-16).
3. panel: 1,024 fixed DEV moments (64 windows x 16 looks, uniform look history, original checkpoint-7 world). Every
   head's look distribution on the same features: total variation between consecutive 25-version snapshots (drift),
   from v3521 to each final candidate, between finals, and each head's probability of covering a zombie.
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR, model as M, predictive_eye as PE, train as T
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
SOURCE = T.ROOT / "artifacts/saccade_ap1/p1_world1"
ARMS = Path.home() / ".cache/saccade_eye_finetune"
DEV = torch.device("cuda")


def ckpt(path):
    return torch.load(path, weights_only=False, map_location="cpu", mmap=True)


def world(path, cfg, split):
    model = M.M0(cfg).to(DEV)
    T.set_reward_values(model, split["train"])
    T.set_location(model, cfg)
    model.load_state_dict(ckpt(path)["model"])
    return model                                       # training's parameter flags and mode (EYE.md: parity needs them)


def release(model, cfg, state, candidate=None, served=None):
    """Run the canonical release in a scratch directory and return its logged row."""
    s = dict(state, trace_rows=0, log_bytes=0)
    if candidate is not None:
        s["candidate"] = candidate
    if served is not None:
        s["published"], s["served_version"] = served
    with tempfile.TemporaryDirectory() as tmp:
        eye = PE.Controller(model, cfg, tmp, DEV, 1)
        eye.load_state(s)
        eye.release(model, D.load_split(cfg)["monitor"], 0)
        return json.loads(Path(tmp, "predictive_gaze.jsonl").read_text().splitlines()[-1])


def compact(row):
    out = {"status": row["status"], "served_version": row["served_version"]}
    for who in ("candidate", "served", "versus"):
        q = row["readings"][who]
        out[who] = None if q is None else {k: {m: round(q[k][m], 6) for m in ("mean", "lower", "upper")}
                                           for k in PE.GUARDS + ("ending_visual",) if q[k] is not None}
    return out


def retrospective(cfg, split):
    logged = {r["version"]: r for r in map(json.loads, (SOURCE / "predictive_gaze.jsonl").read_text().splitlines())
              if "release_frames" in r}
    out = {}
    for k in range(2, 11):
        now, before = ckpt(SOURCE / f"ckpt_{k:02d}.pt")["fixation_controller"], ckpt(SOURCE / f"ckpt_{k - 1:02d}.pt")["fixation_controller"]
        model = world(SOURCE / f"ckpt_{k:02d}.pt", cfg, split)
        row = release(model, cfg, now, served=(before["published"], before["served_version"]))
        old = logged[now["version"]]
        parity = {g: (row["readings"]["candidate"][g]["mean"] - old["readings"][g]["mean"],
                      row["readings"]["candidate"][g]["lower"] - old["readings"][g]["lower"]) for g in PE.GUARDS}
        out[k] = dict(version=now["version"], served_before=before["served_version"], logged_passed=old["passed"],
                      parity_mean_and_lower_difference=parity, **compact(row))
        print(k, now["version"], "logged", old["passed"], "new", row["status"], "parity",
              max(abs(a) for a, b in parity.values()), flush=True)
        del model
        torch.cuda.empty_cache()
    return out


def arms(cfg, split):
    seven, six = ckpt(SOURCE / "ckpt_07.pt")["fixation_controller"], ckpt(SOURCE / "ckpt_06.pt")["fixation_controller"]
    model = world(SOURCE / "ckpt_07.pt", cfg, split)
    out = {}
    for arm in ("slow", "refresh"):
        cand = ckpt(ARMS / arm / "ckpt_07.pt")["fixation_controller"]
        out[arm] = dict(version=cand["version"],
                        against_v3521=compact(release(model, cfg, seven, cand["candidate"], (six["published"], 3521))),
                        against_v4146=compact(release(model, cfg, seven, cand["candidate"], (seven["candidate"], 4146))))
        print(arm, out[arm]["against_v3521"]["status"], flush=True)
    out["original v4146"] = dict(version=4146, against_v3521=compact(release(model, cfg, seven, None, (six["published"], 3521))))
    return out, model, seven


class Capture:
    def __init__(self):
        self.features = []

    def before(self, t, carry, pred):
        return None

    def after(self, t, prev, feat, *rest):
        self.features.append(feat.float().cpu())


@torch.no_grad()
def panel(model, cfg, state):
    """Look features at 1,024 fixed DEV moments, the history at uniform looks, and the zombie cells they show."""
    L = dict(np.load(S.LABELS / "s0_dev_labels.npz"))
    eps = S.episodes(L)
    lens = L["ep_T"].astype(int)
    start = np.r_[0, np.cumsum(lens + 1)][:-1]
    rng = np.random.default_rng(20261216)
    warm, looks, n = 32, 16, 16
    width = warm + looks
    pick = rng.choice(np.flatnonzero(lens >= width + 1), 64, replace=False)
    with tempfile.TemporaryDirectory() as tmp:
        eye = PE.Controller(model, cfg, tmp, DEV, 1)
        eye.load_state(dict(state, trace_rows=0, log_bytes=0))
    eye.mixture.zero_()
    tc = cfg["edm"]["shortcut"]["context_signal"]
    feats, zombie = [], []
    for b in range(0, len(pick), n):
        rows = [(int(e), int(rng.integers(0, lens[e] - width + 1))) for e in pick[b:b + n]]
        look = D.fixation_prior(rng, (n, width))
        recs = [[(e, j + 1, t0 + h, *look[j, h]) for h in range(width)] for j, (e, t0) in enumerate(rows)]
        d = {k: torch.as_tensor(v, device=DEV) for k, v in D.gather(eps, recs, sensor=cfg["memory"]["sensor"]).items() if k != "target"}
        d["first"][:, 0] = True
        with T.autocast(DEV, cfg):
            p, v = model.perception.periphery(d["frames"])
            g = model.perception.sharp(M.crop(d["frames"][:, :warm], d["fixation"][:, :warm]).flatten(0, 1)).unflatten(0, (n, warm))
            reads, rs = model.record.scan(model.record.input(p), d["first"], model.record.zero(n, DEV))
            emb = model.belief.percept_embed(M.Percept(p[:, :warm], g, v[:, :warm], d["fixation"][:, :warm]), rs[:, :warm])
            y, carry = model.belief(model.belief.tokens(emb, *(d[k][:, :warm] for k in ("reward", "terminated", "action"))),
                                    model.belief.initial(n, DEV))
        belief = torch.zeros(n, warm + 1, y.shape[-1], device=DEV)
        belief[:, warm] = y[:, -1]
        cap = Capture()
        tape = torch.rand((n, looks), dtype=torch.float64, device=DEV, generator=torch.Generator(device=DEV).manual_seed(b))
        eye.rollout(d, warm, carry, belief, model.record.zero(n, DEV), tape, tc, b, cap)
        feats.append(torch.stack(cap.features[:looks], 1))                     # [n, looks, 49, width]
        for j, (e, t0) in enumerate(rows):
            for h in range(warm, width):
                s = start[e] + t0 + h
                rel = L["s_zombies_p"][s] - L["s_pos"][s] + [3, 4]
                cells = np.zeros((9, 9), bool)
                for m_, (r_, c_) in zip(L["s_zombies_m"][s], rel):
                    if m_ and 0 <= r_ < 7 and 0 <= c_ < 9:
                        cells[r_, c_] = True
                zombie.append([bool(cells[max(0, cr - 1):cr + 2, max(0, cc - 1):cc + 2].any()) for cr, cc in C.CENTRES.tolist()])
    return torch.cat(feats).flatten(0, 1), np.array(zombie), eye


def distributions(eye, feats, head_state):
    head = GR.LookHead(feats.shape[-1]).to(DEV)
    head.load_state_dict(head_state)
    out = []
    with torch.no_grad():
        for chunk in feats.split(128):
            out.append(GR.probabilities(head, chunk.to(DEV), eye.mean, eye.std, eye.temp, torch.ones((), device=DEV)).cpu())
    return torch.cat(out)


def drift(model, cfg, seven, six):
    feats, zombie, eye = panel(model, cfg, seven)
    tv = lambda a, b: float(0.5 * (a - b).abs().sum(-1).mean())
    cover = lambda p: float((p.numpy() * zombie).sum(-1)[zombie.any(-1)].mean())
    heads = {"v3521": six["published"], "v4146 (original)": seven["candidate"]}
    out = {"moments": len(feats), "moments_with_a_zombie": int(zombie.any(-1).sum())}
    for arm in ("slow", "refresh"):
        snaps = sorted((ARMS / arm / "heads").glob("v*.pt"))
        dist = [distributions(eye, feats, torch.load(s, map_location="cpu")) for s in snaps]
        steps = [tv(a, b) for a, b in zip(dist, dist[1:])]
        heads[f"{arm} final"] = ckpt(ARMS / arm / "ckpt_07.pt")["fixation_controller"]["candidate"]
        out[f"{arm} drift per 25 versions"] = dict(mean=float(np.mean(steps)), last_half=float(np.mean(steps[len(steps) // 2:])),
                                                   snapshots=len(snaps))
    final = {k: distributions(eye, feats, h) for k, h in heads.items()}
    out["total variation from v3521"] = {k: tv(final[k], final["v3521"]) for k in final}
    out["total variation from v4146"] = {k: tv(final[k], final["v4146 (original)"]) for k in final}
    out["zombie coverage"] = {k: cover(p) for k, p in final.items()} | {"uniform": float(zombie[zombie.any(-1)].mean())}
    return out


def main():
    cfg = T.load_cfg()
    split = D.load_split(cfg)
    res = {}
    if "--skip-retrospective" not in sys.argv:
        res["retrospective"] = retrospective(cfg, split)
        (HERE / "evaluate.json").write_text(json.dumps(res, indent=1) + "\n")
    res["arms"], model, seven = arms(cfg, split)
    res["panel"] = drift(model, cfg, seven, ckpt(SOURCE / "ckpt_06.pt")["fixation_controller"])
    (HERE / "evaluate.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["panel"], indent=1))


if __name__ == "__main__":
    main()
