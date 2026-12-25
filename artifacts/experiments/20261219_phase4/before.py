"""Can pre-fixation evidence choose between two crops for their delayed benefit? Diagnostic, no policy release."""

from replay import ROOT, RUN, torch, np, T, DEV, encode, gpu_check, R, M, data
from grade import estimates
from saccade import gaze_rollout as GR
import json, sys


@torch.no_grad()
def extract():
    s = np.load(ROOT / "sites.npz")["sites"]
    gpu_check()
    m, ck = encode.init()
    torch.cuda.set_per_process_memory_fraction(0.4)
    eye = encode.EV.Evaluation(ck, RUN / "unused", True, DEV).rollout(m)
    features = []
    hits = []
    for batch in range(13, 17):
        meta = dict(np.load(RUN / f"meta{batch}.npz"))
        length = int(meta["length"].max())
        rng = encode.EV.generator(DEV, 718311 + batch)
        uniform = torch.rand(24, length, dtype=torch.float64, device=DEV, generator=rng)
        jitter = [
            M.context_noise(
                (
                    torch.zeros(24, min(32, length - k), 81, 16, device=DEV),
                    torch.zeros(24, min(32, length - k), 8, device=DEV),
                ),
                0.875,
                rng,
            )
            for k in range(0, length, 32)
        ]
        np_, nv = (torch.cat(a, 1) for a in zip(*jitter))
        for j in range(24):
            w = batch * 24 + j
            if w % 8 == 0:
                gpu_check()
            z = s[s["w"] == w]
            x = data(w, m)
            t = torch.as_tensor(z["s"].copy(), device=DEV, dtype=torch.long)
            n = len(t)
            with T.autocast(DEV, m.cfg):
                den = m.denoiser
                rec = R.records(x, m, t)[:, None]
                p, v = (
                    x.p[t, None].float() * 0.875 + np_[j, t, None],
                    x.v[t, None].float() * 0.875 + nv[j, t, None],
                )
                base = GR.physical_base(
                    den, p, v, rec, torch.full_like(t[:, None], M.shortcut_code(7, 2, 8)), x.prev[t, None]
                )
                a = den.time_angles(torch.zeros((), device=DEV), x.pos[t, None]).unsqueeze(-3)
                tok = GR.current_tokens(
                    den, base, m.belief.memory(x.bp[t, None]), eye.rotary, (a.cos(), a.sin())
                )
                feat = GR.take_windows(tok, eye.windows)
            prob = GR.probabilities(eye.head, feat, eye.mean, eye.std, eye.temperature, eye.mixture)
            choices = (prob.double().cumsum(-1) < uniform[j, t, None]).sum(1).cpu().numpy()
            hits.extend((choices == z["i"]).tolist())
            where = np.stack([z[k] for k in ("i", "b", "h", "j")], 1).clip(min=0)
            zf = feat[torch.arange(n, device=DEV)[:, None], torch.tensor(where, device=DEV)]
            features.append(((zf.float() - eye.mean) / eye.std).cpu().numpy())
        print(batch, np.mean(hits), flush=True)
    assert np.mean(hits) > 0.9
    np.savez_compressed(RUN / "features.npz", features=np.concatenate(features), reproduced=np.array(hits))


def test():
    f = np.load(ROOT / "paired.npz")
    g = np.load(RUN / "features.npz")
    feat = g["features"].astype(float)
    y = f["score"]
    s = f["sites"]
    out = dict(reproduced=int(g["reproduced"].sum()))
    for tag, tags, forced in [
        ("ordinary", ["32", "64", "128"], False),
        ("return", ["return", "cross"], False),
        ("target", ["return", "cross", "change"], True),
    ]:
        use = np.isin(s["tag"], tags)
        w = s["w"][use]
        a, b, k, j = (4, 5, 2, 1) if forced else (0, 1, 0, int(tag != "ordinary"))
        x = feat[use, k] - feat[use, k + 1]
        delta = y[use, :, b, j].astype(float) - y[use, :, a, j].astype(float)
        pred = np.zeros_like(delta)
        assert np.isfinite(x).all()
        for fold in np.unique(w // 24):
            test = w // 24 == fold
            tr = ~test
            gram = x[tr] @ x[tr].T
            fit = np.linalg.solve(gram + np.eye(len(gram)) * gram.diagonal().mean(), delta[tr])
            pred[test] = (x[test] @ x[tr].T) @ fit
        # A probability of 0.5 for an exact tie. Use only the other draw for testing.
        gain = 0.5 * np.sign(pred[:, ::-1]) * delta
        data = dict(
            policy_over_coin=gain.mean(1),
            draw1=gain[:, 0],
            draw2=gain[:, 1],
            original_over_coin=delta.mean(1) / 2,
            perfect_hindsight=np.abs(delta.mean(1)) / 2,
            choose_first=(np.sign(pred).mean(1) + 1) / 2,
            one_draw_oracle_other=0.5 * (np.sign(delta[:, ::-1]) * delta).mean(1),
        )
        out[tag] = estimates(w, data)
        print(tag, out[tag])
    (ROOT / "before.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
