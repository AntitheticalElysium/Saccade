"""Conditional lower-quantile estimate. No class or outcome label in the fitted networks."""

from .core import np, torch, SEEDS, load, write, save, log, se
from .familiar import positive, path, Bind
from .associate import get
from .refuse import auc
from torch import nn
import torch.nn.functional as f


def query(role):
    codes = load("available_" + role)["kind"]
    ex = load("cues")["values"]
    idx = np.random.default_rng(629174 + int(role == "dev")).integers(64, size=len(codes))
    return torch.tensor(ex[codes, idx]).float()


@torch.no_grad()
def true_score(arms, role, vic):
    q, y = positive(role)
    v = torch.stack(
        [
            (f.normalize(m.q(q), dim=1) * f.normalize(m.k(y), dim=1)).sum(1) * (1.0 if vic else m.beta.exp())
            for m in arms
        ]
    ).mean(0)
    return q, v


def learn(q, v, queries, seed):
    torch.manual_seed(seed + 78)
    net = nn.Sequential(nn.Linear(16, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1))
    mean, sd = v.mean(), v.std()
    y = (v - mean) / sd
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for epoch in range(20):
        for j in torch.randperm(len(v)).split(512):
            d = y[j] - net(q[j])[:, 0]
            loss = torch.maximum(0.10 * d, -0.90 * d).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return [(mean + sd * net(z)[:, 0]).numpy() for z in queries]


def main():
    table = {}
    valid = load("available_valid")
    dev = load("available_dev")
    truth = dev["present"]
    ep = dev["ep"]
    for key in ("store", "vicreg"):
        models = []
        for s in SEEDS:
            if key == "store":
                m = get("store", s)
            else:
                m = Bind("store")
                m.load_state_dict(torch.load(path("vicreg", s), map_location="cpu", weights_only=True))
            models.append(m)
        q, v = true_score(models, "train", key == "vicreg")
        hold, sig = true_score(models, "valid", key == "vicreg")
        features = [hold, query("valid"), query("dev")]
        reg = [learn(q, v, features, s) for s in SEEDS]
        a, b, c = [np.stack([t[i] for t in reg]).mean(0) for i in range(3)]
        va = valid[key] if key == "store" else load("familiar_vicreg_valid")["max"]
        score = dev[key] if key == "store" else load("familiar_vicreg_dev")["max"]
        report = {}
        hit = dev["store_ok"]
        for mode, train, calib, raw in [
            ("pooled", sig.numpy(), va, score),
            ("adaptive", sig.numpy() - a, va - b, score - c),
        ]:
            entry = dict(auc=auc(truth, raw))
            for name, vector in (("correspondence", train), ("label", calib[valid["present"]])):
                threshold = float(np.quantile(vector, 0.1))
                ok = raw >= threshold
                entry[name] = dict(
                    cut=threshold,
                    tpr=se(ep, ok, truth),
                    false=se(ep, ok, ~truth),
                    correct_with_position=se(ep, ok & hit, truth),
                    valid_answer=se(ep, hit, ok),
                )
            report[mode] = entry
            log(
                key,
                mode,
                entry["auc"],
                [
                    (k, round(x["tpr"]["mean"], 4), round(x["false"]["mean"], 4))
                    for k, x in entry.items()
                    if k != "auc"
                ],
            )
        table[key] = report
        save("confidence_" + key, sig=sig.numpy(), pred=a, calib=b, test=c)
    write("conditional", table)


if __name__ == "__main__":
    main()
