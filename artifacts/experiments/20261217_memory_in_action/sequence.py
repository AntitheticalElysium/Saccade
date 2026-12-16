"""Freeze the proposal's first choice. Test just the ordering of the remaining free commands."""

from .core import torch, np, restore, measure, save, read, write, log, RUN, sys, time
from .dataset import dataset, branch
from . import motor, sweep, reach, offers
from torch import nn
from copy import deepcopy

TAGS = ["autoregressive", "scramble"]


class Next(nn.Module):
    def __init__(self):
        super().__init__()
        self.symbol = nn.Embedding(17, 24)
        self.path = nn.GRU(24 + 34, 96, batch_first=True)
        self.delta = nn.Linear(96, 17)

    def forward(self, z, commands, state=None):
        x = torch.cat([self.symbol(commands), z[:, :-1], z[:, 1:]], -1)
        u, h = self.path(x, state)
        return self.delta(u) + z[:, 1:], h


@torch.no_grad()
def load(role):
    key = "path_" + role
    d = dataset(role, "actor")
    if not (RUN / (key + ".npz")).exists():
        net = motor.rebuild("sight", 7731, "cpu")
        ix = torch.arange(len(d["ep"]))
        out = torch.cat([net(d, g)[0][:, :7] for g in ix.split(256)])
        save(key, z=out.log_softmax(2).numpy())
        log(role, len(ix))
    return torch.tensor(restore(key)["z"]), d["act"][:, :7].long(), d["expert"][:, 1:7], d["ep"].numpy()


def costs(z, y):
    return nn.functional.cross_entropy(z.transpose(1, 2), y[:, 1:], reduction="none")


def fit():
    torch.manual_seed(478312)
    tic = time.monotonic()
    z, y, m, _ = load("train")
    v, t, s, e = load("valid")
    model = Next()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)
    best = float(costs(v[:, 1:], t)[s].mean())
    hist = []
    key = None
    for ep in range(14):
        model.train()
        for g in torch.randperm(len(z)).split(512):
            loss = costs(model(z[g], y[g, :-1])[0], y[g])[m[g]].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(v, t[:, :-1])[0]
            score = costs(pred, t)
            value = float(score[s].mean())
            hist.append(value)
            if value < best:
                key = deepcopy(model.state_dict())
                at = ep
                best = value
                record = measure(e, score.numpy(), s.numpy(), costs(v[:, 1:], t).numpy())
            log(ep, value, round(time.monotonic() - tic, 1))
            if key is not None and ep >= at + 3:
                break
    assert key is not None
    write("seq_valid", dict(epoch=at + 1, history=hist, valid=record))
    torch.save(key, RUN / "sequence.pt")


@torch.no_grad()
def generate():
    assert read("seq_valid")["valid"]["difference"] < 0
    model = Next().eval()
    model.load_state_dict(torch.load(RUN / "sequence.pt", map_location="cpu", weights_only=True))
    z, y, m, e = load("dev")
    pred = torch.cat([model(z[g], y[g, :-1])[0] for g in torch.arange(len(z)).split(256)])
    score = measure(e, costs(pred, y).numpy(), m.numpy(), costs(z[:, 1:], y).numpy())
    write("seq_dev", score)
    net = motor.rebuild("sight", 7731, "cpu")
    source = dataset("dev")
    old = restore("devq_plans")
    gen = torch.Generator().manual_seed(170711 + 7 * 50000)
    a, b = [], []
    for g in torch.tensor(old["index"]).split(256):
        logits = net(source, g)[0][:, :7]
        noise = -torch.empty(len(g), 8, 7, 17).exponential_(1.0, generator=gen).log()
        base = (logits[:, None] + noise).argmax(-1)
        h = None
        plan = [base[:, :, 0]]
        v = logits.log_softmax(-1)
        for j in range(6):
            x = v[:, None, j : j + 2].expand(-1, 8, -1, -1).flatten(0, 1)
            fv, h = model(x, plan[-1].reshape(-1, 1), h)
            step = (fv.reshape(len(g), 8, 17) + noise[:, :, j + 1]).argmax(2)
            plan.append(step)
        a.append(base.numpy())
        b.append(torch.stack(plan, -1).numpy())
    np.testing.assert_array_equal(np.concatenate(a), old["plans"])
    u = np.concatenate(b)
    np.testing.assert_array_equal(u[:, :, 0], old["plans"][:, :, 0])
    v = u.copy()
    index = np.random.default_rng(701392).random((len(u), 8, 6)).argsort(axis=1)
    v[:, :, 1:] = np.take_along_axis(u[:, :, 1:], index, axis=1)
    np.testing.assert_array_equal(np.sort(u, 1), np.sort(v, 1))
    for tag, x in zip(TAGS, (u, v)):
        save("dev" + tag + "_plans", **{**old, "plans": x})
    log("Natural log loss", score)


@torch.no_grad()
def report():
    d = dataset("dev")
    scores = {}
    values = {}
    for tag in ["q"] + TAGS:
        z = branch("dev", tag)
        e = z["rows"][:, 0].numpy()
        exposure, far, possible = reach.coverage(tag, z)
        tasks = z["plans"].numpy()
        stats = dict(
            exposure=exposure,
            repeat=measure(e, (tasks[:, :, 1:] == tasks[:, :, :-1]).mean((1, 2))),
            variants=len(np.unique(tasks.reshape(-1, 7), axis=0)),
        )
        pay = z["total"].numpy()
        arr = {"best": pay.max(1), "uniform": pay.mean(1), "remote": far.mean(1)}
        tables = dict(ep=e, pay=pay)
        for key in ("sight", "store"):
            name = key + ":forecast_detach"
            pred = (
                restore("pred_p_q_" + name)["full"]
                if tag == "q"
                else np.stack(
                    [sweep.predict(sweep.rebuild(name, s, "p", "cpu"), d, z)[0].numpy() for s in sweep.SEEDS]
                )
            )
            tables[key] = pred
            arr[key] = pay[np.arange(len(e)), pred.argmax(2)].mean(0)
        save("seq_" + tag, **tables)
        values[tag] = arr
        stats["gain"] = measure(e, arr["store"], y=arr["sight"])
        stats["read"] = measure(e, arr["store"], y=arr["uniform"])
        scores[tag] = stats
        log(tag, stats["gain"], stats["read"])
    for tag in ("q", "scramble"):
        scores["conditional_vs_" + tag] = {
            k: measure(e, v, y=values[tag][k]) for k, v in values["autoregressive"].items()
        }
    write("sequences", scores)


if __name__ == "__main__":
    if "--train" in sys.argv:
        if not (RUN / "sequence.pt").exists():
            fit()
        generate()
    if "--branch" in sys.argv:
        for tag in TAGS:
            offers.collect("dev", 7, tag)
    if "--report" in sys.argv:
        report()
