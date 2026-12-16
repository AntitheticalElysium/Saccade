"""Transport visible content to proposed views. No command-specific contact index is passed to either scorer."""

from .lab import np, torch, OUT, data, save, measure, write, make
from .decide import SEEDS, training, dataset, mlp, predict
from .judge import metric, utility
from .panels import CTRL
from torch import nn
import torch.nn.functional as F
import sys


def mapping():
    m, _, _ = make("cpu")
    loc = m.denoiser.place.location
    emp = torch.tensor(data("geometry")["emp"])
    poses = emp[CTRL].sum(1)
    cells = loc.world.nonzero()[:, 0]
    keys = loc.sightings(loc.phase(torch.zeros(1, 2)))
    q = loc.sightings(loc.phase(poses))
    score = (q @ keys.transpose(1, 2)) / loc.W.shape[0]
    sim, ix = score.max(-1)
    view = sim.double() > m.denoiser.place.null
    save("align", cells=cells.numpy(), source=cells[ix].numpy(), seen=view.numpy())
    print(view.sum(1))


class Aligned(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        info = data("align")
        for k, v in info.items():
            self.register_buffer(k, torch.tensor(v))
        self.register_buffer("plans", torch.tensor(CTRL))
        self.act = nn.Embedding(18, 12)
        self.rec = nn.Linear(256, 4)
        self.current = nn.Linear(64, 4)
        self.obs = mlp(81 * 16 + 9 * 64 + 8 + 2, 128)
        self.body = mlp(256 + 128 + 8 * 12 + 81 * 8, 160)
        self.command = mlp(160 + 60, 128)
        self.ask = nn.Linear(128, 2 * (82 + len(self.cells)))
        self.mix = mlp(164, 96)
        self.head = nn.Sequential(mlp(128 + 96, 160), nn.Dropout(0.1), mlp(160, 96), nn.Linear(96, 10))

    def forward(self, d, i, intervention="full"):
        p = d["p"][i].float()
        raw = torch.cat([p.flatten(1)] + [d[k][i].float().flatten(1) for k in ("g", "v", "fix")], 1)
        c = self.current(F.layer_norm(d["current"][i].float(), (64,))).flatten(1)
        r = self.rec(d["record"][i].float()).flatten(1)
        x = self.body(
            torch.cat([d["b"][i].float(), self.obs(raw), self.act(d["prev"][i]).flatten(1), r, c], 1)
        )
        cmd = self.command(
            torch.cat(
                [x[:, None].expand(-1, 8, -1), self.act(self.plans).flatten(1)[None].expand(len(i), -1, -1)],
                2,
            )
        )
        v = p[:, self.source]
        mask = self.seen[None, :, :, None].expand(len(i), -1, -1, -1)
        if self.mode == "store" and intervention != "empty":
            f = d["field"][i][:, :, self.cells].float()
            if intervention == "shift":
                f = f[:, torch.arange(8) ^ 1]
            supported = f[..., 64:]
            if intervention == "screen":
                supported = supported * mask
            if intervention == "outside":
                supported = supported * (~mask)
            recall = F.layer_norm(f[..., :64], (64,)) * supported
        else:
            recall = v.new_zeros((*v.shape[:-1], 64))
            supported = mask * 0.0
        kv = torch.cat([v * mask, mask.float(), recall, supported], -1)
        q, bias = self.ask(cmd).unflatten(-1, (2, 82 + len(self.cells))).split([82, len(self.cells)], -1)
        att = ((q @ kv.transpose(-1, -2)) / (82**0.5) + bias).softmax(-1)
        z = self.mix((att @ kv).flatten(2))
        return self.head(torch.cat([cmd, z], -1))


def fit():
    mapping()
    v = dataset("valid", field=True)
    tr = dataset("train", field=True)
    for seed in SEEDS:
        for mode in ("sight", "store"):
            path = OUT / f"align_{mode}_{seed}.pt"
            if path.exists():
                continue
            net, h, b = training(tr, v, mode, seed, factory=Aligned)
            torch.save(dict(state=net.state_dict(), history=h, best=b), path)


def test():
    d = dataset("dev", field=True, truth=False)
    # Make omitted inputs genuinely unavailable.
    for k in ("target", "route", "match"):
        del d[k]
    scores = {}
    for seed in SEEDS:
        for mode in ("sight", "store"):
            net = Aligned(mode)
            net.load_state_dict(
                torch.load(OUT / f"align_{mode}_{seed}.pt", map_location="cpu", weights_only=True)["state"]
            )
            for key in ["full", "shift", "screen", "outside", "empty"] if mode == "store" else ["full"]:
                logits = predict(net, d, key)[:, :, 0].numpy()
                scores.setdefault(mode if key == "full" else key, []).append(logits)
    save("reprojected", **{k: np.stack(v) for k, v in scores.items()})


def report():
    s = data("reprojected")
    s["visible"] = data("dev_scores")["visible"]
    d = utility("dev")
    ep, _, more = d["rows"].T
    report = {}
    for group, use, mask in [
        ("ordinary", more == 0, None),
        ("enriched", more == 1, None),
        ("clear", more == 1, d["clear"]),
    ]:
        m = {k: metric(v, d, mask) for k, v in s.items()}
        out = {}
        for k in m:
            delta = m["store"]["total"] - m[k]["total"]
            out[k] = {j: measure(ep, z.mean(0), use, m[k][j].mean(0)) for j, z in m["store"].items()}
            out[k]["delta_per_seed"] = delta[:, use].mean(1)
        report[group] = out
        print(group, out["sight"]["total"], flush=True)
    write("reprojected", report)


if __name__ == "__main__":
    if "--report" not in sys.argv:
        fit()
        test()
    report()
