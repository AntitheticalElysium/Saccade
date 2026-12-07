"""Check whether the same physical state improves the display's first-frame phase read."""
import json

import torch
from torch import nn

from saccade import data as D

from .hidden_evidence import roots
from .play import load_reader
from .sampling_stability import FULL_READER, OUT, REFIT, STOP

PHASES = (0, 1, 2)


def inputs(z):
    return torch.cat((z.mean(1), z.amax(1)), dim=-1)


def train(x, y):
    torch.manual_seed(5379)
    mean, scale = x.mean(0), x.std(0).clamp_min(1e-4)
    model = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.GELU(), nn.Linear(32, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    data = ((x - mean) / scale).clamp(-8, 8)
    for _ in range(220):
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(data), y).backward()
        opt.step()
    return lambda t: model(((t - mean) / scale).clamp(-8, 8)).argmax(-1)


def score(z, y):
    return {f"phase_{i}": [int(((z == i) & (y == i)).sum()), int((y == i).sum())] for i in PHASES}


def main():
    torch.set_num_threads(2)
    chk = torch.load(STOP, weights_only=False, map_location="cpu", mmap=True)
    eps = D.load_split(chk["cfg"])
    who = load_reader(FULL_READER)
    train_set = torch.load(OUT/"hidden-train.pt", weights_only=True)
    dev_set = torch.load(OUT/"hidden-dev.pt", weights_only=True)
    fit = [v for rows in roots(eps["train"], set(), 48).values() for v in rows[:32]]
    test = [v for rows in roots(eps["dev"], set(), 18).values() for v in rows]

    def actual(source, cases, split):
        assert source[3] == [eps[split][i].key for i,t in cases]
        return torch.tensor([int(D.episode_fields(eps[split][i])["game_state"][t]) for i,t in cases])

    y = actual(train_set, fit, "train")
    truth = actual(dev_set, test, "dev")
    baseline = torch.tensor([r[-1] for r in REFIT.P.decode(who, dev_set[1])])
    report = {"existing": score(baseline, truth)}
    for i, k in ((0, "preprojection"), (1, "periphery")):
        probe = train(inputs(train_set[i]), y)
        report[k] = score(probe(inputs(dev_set[i])), truth)
    (OUT/"hidden-phase.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
