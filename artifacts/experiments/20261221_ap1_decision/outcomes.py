"""Forecast-only audit of the stored oracle. No state labels go to a Saccade training run."""

from pathlib import Path
from types import SimpleNamespace
import sys, json, numpy as np, torch
from scipy.special import softmax
from scipy.optimize import minimize
from saccade import model as M, train as T

R = Path(__file__).resolve().parent
P = R.parent
L = P / "20261220_law_demand"
D = Path.home() / ".cache/saccade_runs/20261220_law_demand/data"
std = np.array([20, 25, 30, 25, 2], float)
width = np.array([32, 40, 50, 50, 4], float)
lawset = json.load(open(L / "demand.json"))["selection"]["laws"]
assert lawset == ["thirst_period", "hunger_period", "fatigue_period", "recover_period", "zombie_damage"]
tags = ["neutral", "true", "damage", "clocks", "other", "past", "control"]


def read(g):
    meta = dict(np.load(D / f"meta{g}.npz"))
    rules = json.load(open(D / f"batch{g}.json"))["rules"]
    val = np.array([[r.get(k, s) for k, s in zip(lawset, std)] for r in rules])
    return meta, val


def data(g):
    m, value = read(g)
    seq = []
    for i, t in enumerate(m["length"]):
        valid = m["valid"][i, :t] & ~m["first"][i, :t]
        assert valid.sum() == 5000
        labels = np.rint(m["reward"][i, :t] * 10).astype(int) + 12
        just = np.eye(26)[labels] * valid[:, None]
        h = np.r_[np.zeros((1, 26)), just.cumsum(0)]
        a = np.flatnonzero(m["first"][i, :t])
        assert a[0] == 0 and np.all(m["done"][i, a[1:] - 1])
        freq = h[a] / np.maximum(h[a].sum(1, keepdims=True), 1)
        seq.append((np.sqrt(freq), a))
    return m, value, seq


def fit():
    xx = []
    yy = []
    ww = []
    for g in range(28, 37):
        _, v, seq = data(g)
        for j, (f, a) in enumerate(seq):
            if len(f) > 1:
                xx.append(f[1:])
                yy.extend([int(v[j, -1]) - 1] * (len(f) - 1))
                ww.extend([1.0 / (len(f) - 1)] * (len(f) - 1))
    x = np.concatenate(xx)
    mu = x.mean(0)
    sd = x.std(0).clip(0.005)
    x = np.c_[(x - mu) / sd, np.ones(len(x))]
    y = np.eye(5)[np.asarray(yy)]
    weights = np.asarray(ww)

    def loss(vec):
        w = vec.reshape(-1, 5)
        score = softmax(x @ w, axis=1)
        return -np.sum(weights[:, None] * y * np.log(score.clip(1e-50))) + 0.5 * np.sum(w * w), (
            x.T @ (weights[:, None] * (score - y)) + w
        ).flatten()

    f = minimize(
        loss, np.zeros((x.shape[1], 5)).flatten(), jac=True, method="L-BFGS-B", options=dict(maxiter=500)
    )
    assert f.success

    def predict(X):
        p = softmax(np.c_[(X - mu) / sd, np.ones(len(X))] @ f.x.reshape(-1, 5), axis=1)
        return np.c_[p.argmax(1) + 1, p @ np.arange(1, 6)]

    return predict


def details(g, decoder):
    m, val, seq = data(g)
    length = m["length"]
    n = len(length)
    z = dict(np.load(L / "run" / f"label{g}.npz"))
    a, b = z["lane"], z["frame"]
    dmg = z["law"] == 7
    hit = np.zeros_like(m["first"])
    hit[a[dmg], b[dmg]] = True
    assert np.all(~m["first"][hit])
    assert np.all(m["life"][a, b] == z["life"]) or np.all(m["life"][a, b] - 1 == z["life"])
    fresh = hit.copy()
    recalled = hit.copy()
    estimate = np.full_like(m["reward"], 2.0)
    guess = estimate.copy()
    cut = m["first"].copy()
    cut[:, 0] = False
    for j, (f, starts) in enumerate(seq):
        u = decoder(f)
        u[0] = 2
        for h, i in enumerate(starts):
            end = starts[h + 1] if h + 1 < len(starts) else length[j]
            estimate[j, i:end] = u[h, 1]
            guess[j, i:end] = u[h, 0]
            encounters = np.flatnonzero(hit[j, i:end]) + i
            fresh[j, encounters[1:]] = False
            if not hit[j, :i].any():
                recalled[j, i:end] = False
    return dict(
        varied=z["varied"],
        values=val,
        estimate=estimate,
        guess=guess,
        new_life=cut,
        hit=hit,
        eligible=fresh & recalled,
        first=m["first"],
        valid=m["valid"],
        dead=m["done"],
        length=length,
    )


def prepare():
    decode = fit()
    all_data = []
    for g in range(37, 41):
        q = details(g, decode)
        np.savez_compressed(R / "run" / f"meta{g}.npz", **q)
        all_data.append(q)
    fields = {k: np.concatenate([q[k] for q in all_data]) for k in all_data[0]}
    for cohort in ["new_life", "eligible", "hit"]:
        for grp, subset in [("all", np.ones(96, bool)), ("varied", fields["varied"])]:
            a, b = np.where(fields[cohort] & subset[:, None])
            true = fields["values"][a, -1]
            print(
                grp,
                cohort,
                len(a),
                len(np.unique(a)),
                np.mean(true == fields["guess"][a, b]),
                np.mean(true == 2),
                flush=True,
            )


def model(arm, device):
    ck = torch.load(
        P.parent / "saccade_ap1/p1_world1/ckpt_10.pt", weights_only=False, map_location="cpu", mmap=True
    )
    a = torch.load(L / "run" / f"{arm}_1800.pt", weights_only=False, map_location="cpu", mmap=True)
    assert a["k"] + 1 == 1800 and a["arm"] == arm
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    if arm == "oracle":
        m.belief.oracle = torch.nn.Linear(5, 256, bias=False)
    missing, extra = m.load_state_dict(a["model"], strict=False)
    assert not extra and not any(k.startswith(("belief.", "outcome.")) for k in missing)
    if arm == "oracle":
        assert torch.equal(m.belief.oracle.weight, a["oracle"]["weight"])
    return m.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def score(m, g, oracle, smoke=False):
    d = next(m.parameters()).device
    meta, val = read(g)
    z = dict(np.load(R / "run" / f"meta{g}.npz")) if g >= 37 else meta
    length = meta["length"]
    data = [np.load(D / f"{g}_{k}.npy", mmap_mode="r") for k in ("p", "g", "v", "fix")]
    N = 24
    ds = (val - std) / width
    if not oracle:
        hist = np.zeros((24, 5250, 256), np.float16)
    modes = tags[:-1] if oracle else tags[-1:]
    out = {k: np.full((*z["first"].shape, 2), np.nan, np.float32) for k in modes}
    for lane in range(0, N if not smoke else 4, 4):
        mm = slice(lane, lane + 4)
        carries = {k: m.belief.initial(4, d) for k in modes}
        rec = m.record.zero(4, d)
        for t in range(0, 192 if smoke else int(length[mm].max()), 64):
            hi = min(t + 64, data[0].shape[1])
            si = (mm, slice(t, hi))
            b = hi - t
            if b < 1:
                break

            def get(u):
                return torch.as_tensor(u[si].copy(), device=d)

            obs = M.Percept(*[get(k).float() for k in data[:3]], get(data[3]).long().clamp(1, 7))
            first = get(meta["first"])
            ac = get(meta["act"]).long().clamp_min(0)
            r = get(meta["reward"]).float()
            dead = get(meta["done"])
            y = torch.as_tensor(meta["reward"][mm, t + 1 : hi + 1].copy(), device=d).float()
            term = torch.as_tensor(meta["done"][mm, t + 1 : hi + 1].copy(), device=d)
            seq = first.long().cumsum(1).repeat_interleave(2, 1)
            with T.autocast(d, m.cfg):
                _, rs = m.record.scan(m.record.input(obs.p, obs.g, obs.fix), first, rec)
                rec = rs[:, -1].clone()
                emb = m.belief.percept_embed(obs, rs)
                for k in modes:
                    x = emb
                    if oracle:
                        vec = np.broadcast_to(ds[mm, None], (4, b, 5)).copy()
                        if k == "neutral":
                            vec.fill(0.0)
                        if k in ["damage", "other", "past"]:
                            vec[:, :, :4] = 0.0
                        if k == "clocks":
                            vec[:, :, 4] = 0.0
                        if k == "other":
                            vec[:, :, 4] = (((val[mm, -1] + 1) % 5 + 1 - 2) / 4)[:, None]
                        if k == "past":
                            vec[:, :, 4] = (z["estimate"][si] - 2) / 4
                        x = x + m.belief.oracle(torch.tensor(vec, dtype=x.dtype, device=d)).to(x.dtype)
                    hidden, carries[k] = m.belief(m.belief.tokens(x, r, dead, ac), carries[k], seq)
                    features = m.outcome.features(hidden[:, 1::2], None)
                    if not oracle:
                        hist[mm, t + 1 : hi + 1] = features.half().cpu().numpy()
                    lp = m.outcome.reward_logp(features, y)
                    cont = torch.nn.functional.logsigmoid(
                        torch.where(term, -1.0, 1.0) * m.outcome.cont_logit(features, y).float()
                    )
                    out[k][mm, t + 1 : hi + 1] = torch.stack([lp, cont], 2).float().cpu().numpy()
    if oracle:
        assert np.array_equal(out["true"][~z["varied"]], out["neutral"][~z["varied"]], equal_nan=True)
    if not smoke:
        needed = z["valid"] & ~z["first"]
        assert np.isfinite(out[modes[0]][needed]).all()
        if not oracle:
            assert np.isfinite(hist).all()
            np.save(R / "run" / f"state_{g}.npy", hist[needed].reshape(24, 5000, 256))
        np.savez_compressed(R / "run" / f"scores_{g}_{modes[0]}.npz", **out)


def evaluate(smoke):
    sys.path.insert(0, str(P / "20261220_aw1_campaign"))
    from net import setup, guard

    setup()
    for arm in ("oracle", "control"):
        m = model(arm, "cuda")
        for g in [37] if smoke else list(range(37, 41)) + ([] if arm == "oracle" else list(range(28, 37))):
            if (
                not smoke
                and (R / "run" / f"scores_{g}_{'neutral' if arm == 'oracle' else 'control'}.npz").exists()
            ):
                continue
            guard()
            score(m, g, arm == "oracle", smoke)
            print("scored", arm, g, flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        evaluate(sys.argv[1] == "smoke")
