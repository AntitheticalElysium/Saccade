"""Rescore the archived Phase 3 trained belief on its own persistent histories, including reward predictions."""

import sys, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "20261218_memory_in_belief"))
import evaluate as E
from evaluate import torch, np, M, T, MM, DEV
from types import SimpleNamespace

D = Path.home() / ".cache/saccade_runs/20261218_request_context/data"


@torch.no_grad()
def main():
    from importlib import import_module

    sys.path.insert(0, str(ROOT.parent / "20261220_aw1_campaign"))
    from net import setup, guard

    setup()
    ck = torch.load(
        ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt",
        weights_only=False,
        mmap=True,
        map_location="cpu",
    )
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    m.belief.read = MM.Read()
    core = torch.load(E.OUT / "final_1800.pt", map_location="cpu", mmap=True, weights_only=False)
    m.belief.load_state_dict(core["belief"])
    m = m.eval().to(DEV).requires_grad_(False)
    assert core["k"] + 1 == 1800

    def edit(s, t):
        s.mask[1] &= ~s.earlier[1].bool()
        s.mask[2].zero_()

    totals = []
    tic = time.time()
    for g in range(9, 13):
        meta = dict(np.load(D / f"meta{g}.npz"))
        for j in range(24):
            if not j % 4:
                guard()
            n = int(meta["length"][j])
            z = {k: v[j, :n] for k, v in meta.items() if v.ndim > 1}
            z.update(n=n)
            x = SimpleNamespace(z=z, n=n, world=24 * g + j)
            for key in ("p", "g", "v", "fix"):
                data = np.load(D / f"{g}_{key}.npy", mmap_mode="r")
                value = torch.tensor(data[j, :n], device=DEV)
                setattr(x, key, value.long() if key == "fix" else value)
            xp = MM.Experience(x, z)
            used = E.beliefs(m, x, xp, copies=3, edit=edit)
            off = E.beliefs(m, x, xp, copies=1, read=False)
            pri = torch.cat([used, off], 0)
            valid = torch.tensor(z["valid"] & ~z["first"], device=DEV)
            assert int(valid.sum()) == 5000
            r = torch.tensor(z["reward"], device=DEV)[valid][None].float().expand(4, -1)
            done = torch.tensor(z["done"], device=DEV)[valid][None]
            with T.autocast(DEV, m.cfg):
                feat = m.outcome.features(pri[:, valid], None)
                lp = m.outcome.reward_logp(feat, r)
                cont = torch.nn.functional.logsigmoid(
                    torch.where(done, -1.0, 1.0) * m.outcome.cont_logit(feat, r).float()
                )
            a = torch.stack([lp, cont], 2).cpu().numpy()
            assert np.isfinite(a).all()
            totals.append(a)
            if not j % 4:
                print(g, j, len(totals), round(time.time() - tic, 1), flush=True)
    arr = np.stack(totals)
    np.savez_compressed(ROOT / "run" / "historic.npz", scores=arr)
    grade(arr)


def grade(arr):
    total = arr.astype(float).sum(3).mean(2)
    labels = ("intact", "cut", "deny", "off")
    w = np.random.default_rng(19120).multinomial(96, np.full(96, 1 / 96), 10000)
    scores = {}
    for i, name in enumerate(labels):
        delta = total[:, 0] - total[:, i]
        scores[name] = dict(
            negative_log_score=float(-total[:, i].mean()),
            gain_from_intact=[float(delta.mean()), *np.quantile(w @ delta / 96, [0.0125, 0.9875]).tolist()],
            peak_difference=float(abs(arr[:, 0] - arr[:, i]).max()),
        )
    (ROOT / "historical.json").write_text(json.dumps(scores, indent=1) + "\n")
    np.savez_compressed(ROOT / "historical.npz", by_world=total)
    print(scores, flush=True)


if __name__ == "__main__":
    main()
