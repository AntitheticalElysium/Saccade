"""Which moments received attention? Selection is compared to interventions in match.py."""

from .core import torch, np, load, RUN, SEEDS, write, log
from .match import Match


@torch.no_grad()
def run():
    report = {}
    natural = load("event_dev")
    f = load("offers_p_dev_q")
    e = f["e"]
    a = torch.tensor(natural["a"][e]).long()
    r = torch.tensor(natural["r"][e]).float()
    take = torch.arange(a.size(1))[None] < torch.tensor(f["t"])[:, None]
    for s in SEEDS:
        m = Match()
        m.load_state_dict(
            torch.load(RUN / f"matching_{s}_learned.pt", weights_only=True, map_location="cpu")["state"]
        )

        def weight(x, reward):
            return m.event(torch.cat([m.cmd(x), reward[..., None]], -1)).exp().squeeze(-1)

        w = weight(a, r) * take
        w = w / (w.sum(1, keepdims=True) + m.null.exp())
        data = load(f"match_education_{s}")
        q = load("lesson")
        sel = data["sel"]
        trial = (q["serial"].repeat(2)[sel] >= 640) & (q["keep"].ravel()[sel]) & (sel % 2 == 0)
        pay = np.array([q["raw"][j // 2, 0] for j in sel])
        end = q["terminal"][sel // 2, 0]
        outcome = (pay * ((end.cumsum(-1) - end) == 0) * 0.997 ** np.arange(5)).sum(-1).mean(2)
        ans = outcome.argmax(1)
        u = (np.ptp(outcome, axis=1) > 0.2) & trial
        dec = u & u[np.arange(len(u)) ^ 2] & u[np.arange(len(u)) ^ 4] & u[np.arange(len(u)) ^ 6]
        dec &= (
            (ans != ans[np.arange(len(u)) ^ 2])
            & (ans != ans[np.arange(len(u)) ^ 4])
            & (ans == ans[np.arange(len(u)) ^ 6])
        )
        result = {}
        for k in ["learned", "empty", "first", "exchange", "random"]:
            result[k] = float((data[k].argmax(1) == ans)[dec].mean())
        cut = match_scenes()
        wf = weight(cut[0], cut[1])
        gen = wf[:, 0] / (wf.sum(1) + m.null.exp())
        ratio = weight(torch.tensor([5]), torch.tensor([1.0])) / weight(
            torch.tensor([5]), torch.tensor([0.0])
        )
        vals = {
            "accuracy": result,
            "paid_to_unpaid_same_action_factor": float(ratio),
            "first_mass_on_transfer": float(gen.mean()),
            "on_natural_past": dict(
                mean_mass_first=float(w[:, 0].mean()),
                mean_mass_interactions=float((w * (a == 5)).sum(1).mean()),
                mean_mass_positive=float((w * (r > 0)).sum(1).mean()),
                mean_null=float(1 - w.sum(1).mean()),
            ),
        }
        report[s] = vals
        log(s, vals)
    write("mechanism", report)


def match_scenes():
    z = load("lesson")
    idx = np.flatnonzero((z["serial"] >= 640) & z["keep"][:, 0])
    hist = []
    for k in range(640, 896, 4):
        q = load(f"education_{k:04d}")
        hist.append([q["past"][:, :26], q["pay"][:, :26]])
    i = idx - 640 * 4
    a, r = [torch.tensor(np.concatenate(v)[i]) for v in zip(*hist)]
    assert (r[:, 0] == 1).all() and ((a == 5).sum(1) == 1).all()
    return a.long(), r.float()


if __name__ == "__main__":
    run()
