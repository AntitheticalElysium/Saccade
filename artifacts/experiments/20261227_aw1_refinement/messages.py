"""Secondary controls on what reaches the eye. No additional world updates.
Rankers trained only on demonstration choices. Do not choose a live arm here.
"""

from look_rank import normal, features, fetch, SEEDS, TEMP, Rank, HERE
from paired import estimate
import torch, numpy as np, json, sys
from torch import nn
from torch.nn import functional as F


class Population(nn.Module):
    """A location selects among the eight pre-look vectors at the original parameter count."""

    def __init__(self):
        super().__init__()
        self.win = nn.Sequential(nn.Linear(512, 64), nn.GELU())
        self.message = nn.Linear(256, 128, bias=False)
        self.raw = nn.Linear(64, 1, bias=False)
        self.match = nn.Linear(64, 1, bias=False)

    def forward(self, x, q):
        w = self.win(x)
        k, v = self.message(q).chunk(2, -1)
        alpha = ((w @ k.transpose(-1, -2)) / 8.0).softmax(-1)
        return (self.raw(w) + self.match(w * (alpha @ v)))[:, None]


def prepare(test):
    # Pair whole games. Use the same rule as the other cue swaps.
    gs = test["episode"]
    n = len(np.unique(gs))
    assert n % 2 == 0
    order = np.zeros(len(gs), int)
    for j in range(n):
        match = (j + n // 2) % n
        ix = np.flatnonzero(gs == j)
        donor = np.flatnonzero(gs == match)
        best = np.abs(test["t"][ix, None] - test["t"][donor]).argmin(1)
        order[ix] = donor[best]
    assert not (gs == gs[order]).any()
    return order, gs % (n // 2)


def fit(message, data, train, test, seed, epochs=24):
    torch.manual_seed(seed)
    model = Population() if message == "population" else Rank(1)
    a = normal(train["features"], (0, 1))
    f = features(train["features"], a)
    xt = features(test["features"], a)
    order, _ = prepare(test)

    def encode(z):
        channel = lambda k: features(z[k], normal(train[k], 0))
        if message == "population":
            return channel("population")
        if message == "both":
            return torch.cat((channel("belief"), channel("intent")), -1)[:, None]
        return F.pad(channel(message), (0, 512 - z[message].shape[-1]))[:, None]

    origin = encode(train)
    held = encode(test)
    exchanged = held[order].clone()
    if message == "both":
        exchanged[:, :, :256] = held[:, :, :256]
    target = torch.tensor(train["target"][:, 0], dtype=torch.float32)
    target -= target.mean(1, keepdim=True)
    target /= target.square().mean().sqrt().clamp(min=1.0e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rnd = torch.Generator().manual_seed(seed + 17)
    for t in range(epochs):
        for group in opt.param_groups:
            group["lr"] = 0.001 * (0.55 + 0.45 * np.cos(np.pi * t / epochs))
        for b in torch.randperm(len(f), generator=rnd).split(64):
            z = model(f[b], origin[b])[:, 0, :, 0]
            loss = (z - z.mean(1, keepdim=True) - target[b]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():

        def forecast(q):
            return (model(xt, q)[:, 0, :, 0].double() / TEMP).softmax(-1).numpy()

        return forecast(held), forecast(exchanged)


def compare(train, test, epochs=24):
    gs = test["episode"]
    _, paired = prepare(test)
    a = sum(p.numel() for p in Population().parameters())
    assert a == sum(p.numel() for p in Rank(1).parameters())
    assert np.allclose(train["intent"], train["population"][:, 0])
    assert np.allclose(test["intent"], test["population"][:, 0])
    arms = {}
    out = {}
    for message in ("intent", "belief", "both", "population", "proposal"):
        r = np.array([fit(message, None, train, test, k, epochs) for k in SEEDS])
        arms[message] = r
        dif = r[:, 0] - r[:, 1]
        values = (dif * test["target"][None, :, 0]).sum(-1)
        delta = dif.mean(0)
        y = [
            values.mean(0),
            (delta * test["target"][:, 1]).sum(-1),
            (delta * test["accuracy"][:, 0]).sum(-1),
            delta.__abs__().sum(-1) / 2,
        ]
        out[message] = dict(zip(["correct_minus_swap", "low", "accuracy", "tv"], estimate(y, paired)))
        out[message]["seeds"] = values.mean(-1)
        print(message, np.round(out[message]["correct_minus_swap"], 6), flush=True)
    for message, value in arms.items():
        diff = (value[:, 0] - arms["belief"][:, 0]).mean(0)
        x = [(diff * z).sum(-1) for z in (test["target"][:, 0], test["target"][:, 1], test["accuracy"][:, 0])]
        out[message]["over_belief"] = dict(zip(["score", "low", "accuracy"], estimate(x, gs)))
    return dict(measurement=out, n=len(gs), games=len(np.unique(gs)), parameters=a), arms


def report(tags, train_count, test_count):
    for tag in tags:
        train, ids, which = fetch(tag, "train", train_count)
        test, other, checkpoint = fetch(tag, "dev", test_count)
        assert not ids & other and which == checkpoint
        computed, p = compare(train, test)
        with np.load(HERE / "run" / tag / f"choices_{train_count}_{test_count}.npz") as controls:
            for name in ("intent", "belief"):
                np.testing.assert_allclose(controls[name], p[name][:, 0], rtol=1.0e-7, atol=1.0e-7)
                np.testing.assert_allclose(controls[name + "_swap"], p[name][:, 1], rtol=1.0e-7, atol=1.0e-7)
        (HERE / (tag + "_extra_messages.json")).write_text(
            json.dumps(computed, indent=1, default=lambda z: z.tolist()) + "\n"
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    report(sys.argv[1].split(","), int(sys.argv[2]), int(sys.argv[3]))
