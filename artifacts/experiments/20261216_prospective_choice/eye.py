"""Fixed copy of 33054f64 qualify with two extra head pairs and raw rows, no publication."""

from importlib import import_module
import time
import tempfile
from copy import deepcopy
from torch.nn import functional as F
from saccade import chooser as C, gaze_credit as GC, predictive_eye as PE
from saccade.predictive_eye import Trace
from .lab import M, D, torch, np, OUT, save, write


@torch.no_grad()
def capture(model, eye, episodes, slow, refresh):
    """The release test (AGENT.md decision 3 item 7; Codex's 20261208_ap1_handoff_speed/evaluate.py and
    20261207_ap1p4_finetune/eye_qualification.py). Held-out windows: each monitor episode's interior window and, when it
    terminates, its ending window. From a common warm-up at uniform looks, each arm acquires its own looks and belief:
    the candidate at the inference share, and uniform. Reciprocal pairs (Codex's review, 20261211_ap1_review): each
    pair's two independent tapes are scored in both assignments, the warm-up, diffusion noise and visual probe held, so
    a neutral eye cancels exactly. Scored per look: the forecasts of the next reward and of continuation; at the last
    look, the teacher's future visual credit for a probe window the arms share (gaze_credit.scores). Neither arm reads
    the place memory: the visual credit is the store-free diagnostic, labelled as such. The ordinary visual guard reads
    interior windows (an ending window's last look forecasts a terminal frame, logged as ending_visual). Once a head is
    served it runs too, on the candidate's tapes, so the two heads differ only by their weights. Returns per cohort the
    mean difference and its one-sided 95% bounds, resampling episodes: candidate minus uniform, served minus uniform
    and candidate minus served (None before the first release), and the panel's census."""
    r, cfg, dev, den = eye.settings["release"], eye.cfg, eye.device, model.denoiser
    share = eye.settings["inference_share"]
    warm, n = r["warm"], cfg["data"]["streams"]
    L = warm + r["looks"] + 1
    tc = cfg["edm"]["shortcut"]["context_signal"]
    tau, code = tc / den.k_max, M.shortcut_code(tc, den.k_max.bit_length() - 1, den.k_max)
    rng = np.random.default_rng(r["seed"])
    roots = []  # (episode, last frame, ending window)
    for i, ep in enumerate(episodes):
        if ep.T >= L:
            roots.append((i, int(rng.integers(L - 1, ep.T)), 0))
            if bool(D.episode_fields(ep)["terminated"][-1]):
                roots.append((i, ep.T, 1))
    census = dict(
        episodes=len(episodes),
        too_short=sum(ep.T < L for ep in episodes),
        roots=len(roots),
        kept=len(roots) // n * n,
    )
    roots = np.array(roots[: census["kept"]])
    autocast = torch.autocast(dev.type, torch.bfloat16, enabled=cfg["p1"]["precision"] == "bf16_autocast")
    fields = ("reward", "terminated", "action")
    served, mixture = deepcopy(eye.published.state_dict()), eye.mixture.clone()
    heads = [
        (0.0, None, 0),
        (share, deepcopy(eye.candidate.state_dict()), 1),
        (0.0, None, 1),
        (share, None, 0),
    ]
    if eye.served_version:  # the served head on the same tapes
        heads += [(share, served, 1), (share, None, 0)]
    heads += [(share, slow, 1), (share, None, 0), (share, refresh, 1), (share, None, 0)]
    assert len(heads) == 10
    rows = []
    try:
        for pair in range(12):
            if (OUT / f"eye{pair:02}.npz").exists():
                continue
            tic = time.monotonic()
            rows = []
            for b in range(0, len(roots), n):
                batch, seed = roots[b : b + n], r["seed"] * 1_000_003 + pair * 10_007 + b
                look = D.fixation_prior(np.random.default_rng(seed), (n, L))
                recs = [
                    [(int(e), j + 1, t, *xy) for t, xy in zip(range(end - L + 1, end + 1), look[j])]
                    for j, (e, end, _) in enumerate(batch)
                ]
                d = {
                    k: torch.as_tensor(v, device=dev)
                    for k, v in D.gather(episodes, recs, sensor=cfg["memory"]["sensor"]).items()
                    if k != "target"
                }
                d["first"][:, 0] = True
                gen = torch.Generator(device=dev).manual_seed(seed)
                tapes = torch.rand((2, n, L - warm), dtype=torch.float64, device=dev, generator=gen)
                probe = torch.randint(len(C.CENTRES), (n,), device=dev, generator=gen)
                with autocast:
                    p, v = model.perception.periphery(d["frames"])
                    g = model.perception.sharp(
                        M.crop(d["frames"][:, :warm], d["fixation"][:, :warm]).flatten(0, 1)
                    ).unflatten(0, (n, warm))
                    reads, rs = model.record.scan(
                        model.record.input(p), d["first"], model.record.zero(n, dev)
                    )
                    emb = model.belief.percept_embed(
                        M.Percept(p[:, :warm], g, v[:, :warm], d["fixation"][:, :warm]), rs[:, :warm]
                    )
                    y, carry = model.belief(
                        model.belief.tokens(emb, *(d[k][:, :warm] for k in fields)),
                        model.belief.initial(n, dev),
                    )
                belief = torch.zeros(n, warm + 1, y.shape[-1], device=dev)
                belief[:, warm] = y[:, -1]
                noise = (
                    tau * p + (1 - tau) * torch.randn(p.shape, device=dev, generator=gen),
                    tau * v + (1 - tau) * torch.randn(v.shape, device=dev, generator=gen),
                    (1 - tau) * torch.randn((n, L, M.G, den.inp[1].in_features), device=dev, generator=gen),
                )
                pc, vc, ng = noise
                t, past = L - 2, slice(L - 10, L - 2)
                rw, end = d["reward"][:, warm + 1 :], d["terminated"][:, warm + 1 :]
                arm = []  # uniform A, candidate B, uniform B, candidate A (+ served B, served A)
                for share_, head, tape in ((s, h, tapes[i]) for s, h, i in heads):
                    if head is not None:
                        eye.published.load_state_dict(head)
                    eye.mixture.fill_(share_)
                    audit = Trace(t)
                    choice, _ = eye.rollout(
                        d, warm, carry, belief, model.record.zero(n, dev), tape, tc, seed, audit
                    )
                    choice, b_ = (
                        choice[:, :-1],
                        torch.stack(audit.beliefs, 1),
                    )  # looks at, beliefs before warm..L-2 / L-1
                    with autocast:
                        h = model.outcome.features(b_[:, 1:], None)
                        lp = model.outcome.reward_logp(h, rw).float()
                        cl = F.logsigmoid(
                            torch.where(end, -1.0, 1.0) * model.outcome.cont_logit(h, rw).float()
                        )
                        xy = eye.rollout.centres[choice[:, -9:-1]]
                        fine = model.perception.sharp(
                            M.crop(d["frames"][:, past], xy).flatten(0, 1)
                        ).unflatten(0, (n, 8))
                        cache = GC.prefix_cache(
                            den,
                            (pc[:, past], tau * fine + ng[:, past], vc[:, past]),
                            torch.full_like(d["prev_action"][:, past], code),
                            d["prev_action"][:, past],
                            (model.belief.memory(b_[:, -10:-2]), reads[:, past]),
                            xy,
                            None,
                            d["position"][:, past],
                        )
                        idx = torch.arange(n, device=dev)
                        visual = GC.scores(
                            model,
                            cfg,
                            M.Percept(p, ng, v, d["fixation"]),
                            d,
                            reads,
                            rs,
                            idx,
                            torch.full_like(idx, t),
                            choice[:, -1:],
                            probe,
                            seed,
                            (pc[:, t : t + 1], ng[:, t : t + 1], vc[:, t : t + 1]),
                            (model.belief.memory(b_[:, -2:-1]), reads[:, t : t + 1]),
                            cache,
                            audit.carry,
                        )[:, 0, 1]
                    arm.append((lp, cl, visual.float()))
                for j in range(2):
                    row = dict(
                        episode=batch[:, 0],
                        ending=batch[:, 2] == 1,
                        reward=rw.cpu().numpy(),
                        end=end.cpu().numpy(),
                    )
                    for n0, mx in enumerate([1, 4, 6, 8]):
                        for field, a0, z0 in zip(
                            ("lp", "cl", "visual"), arm[mx + (2 * j if mx == 1 else j)], arm[2 * j]
                        ):
                            row[str(n0) + field] = (a0 - z0).cpu().numpy()
                    rows.append(row)
            save(f"eye{pair:02}", **{k: np.concatenate([z[k] for z in rows]) for k in rows[0]})
            print(pair + 1, census, time.monotonic() - tic, flush=True)
    finally:
        eye.published.load_state_dict(served)
        eye.mixture.copy_(mixture)


def main():
    src = import_module("artifacts.experiments.20261216_eye_finetune.evaluate")
    base = src.ckpt(src.SOURCE / "ckpt_07.pt")
    cfg = base["cfg"]
    split = D.load_split(cfg)
    model = src.world(src.SOURCE / "ckpt_07.pt", cfg, split)
    six = src.ckpt(src.SOURCE / "ckpt_06.pt")["fixation_controller"]
    seven = base["fixation_controller"]
    cand = [src.ckpt(src.ARMS / x / "ckpt_07.pt")["fixation_controller"] for x in ["slow", "refresh"]]
    for k in cand:
        print("head", k["version"], k.keys())
        for key in ("mean", "std"):
            if key in k:
                print(key, (k[key] - seven[key]).abs().max().item())
    with tempfile.TemporaryDirectory() as tmp:
        eye = PE.Controller(model, cfg, tmp, src.DEV, 1)
        eye.load_state(
            dict(seven, trace_rows=0, log_bytes=0, published=six["published"], served_version=3521)
        )
        write("release_spec", eye.settings["release"])
        capture(model, eye, split["monitor"], *[k["candidate"] for k in cand])


if __name__ == "__main__":
    main()
