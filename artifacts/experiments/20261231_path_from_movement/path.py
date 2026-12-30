"""Six Mamba layers and AP1.7's spatial head, given nothing but sensed movement and commands (PLAN.md). Processor only.

    ./run.sh path.py LESSON DOSES          # LESSON: likelihood | position | both | counted  -> OUT/LESSON-DOSE.json
"""
import json, math, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261230_ap17"))
from startup import D, M, SP, F, cfg17, nn, np, runtime, torch
import relation17 as S
import senses

OUT = Path.home() / ".cache/saccade_runs/20261231_path_from_movement"
LAGS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
T, CAP, DOSE = 64, 1001, 2500


def walks():
    """Every recorded walk's movement (forward, left, turn) and commands: training and held-out ones."""
    path = OUT / "movement.npz"
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        split, out = D.load_split(cfg17()), {}
        for name in ("train", "dev"):
            f = [D.episode_fields(e) for e in split[name]]
            out[name] = np.stack([SP.motion(x["geometry"]).numpy() for x in f]).astype(np.float32)
            out[name + "_did"] = np.stack([np.r_[-1, x["actions_taken"].numpy()] for x in f]).astype(np.int64) + 1
            out[name + "_id"] = np.array([(e.shard, e.slot) for e in split[name]])
        np.savez(path, **out)
    return dict(np.load(path))


def sums(felt):
    """Where the sensed steps, added up, have taken it: the counted place, drift and all [.., 4]."""
    x = torch.as_tensor(senses.reference(np.asarray(felt)))
    return torch.stack([x[..., 0] / 10, x[..., 1] / 10, x[..., 2].cos(), x[..., 2].sin()], -1)


class Traveller(nn.Module):
    def __init__(self, b, counted=False):
        super().__init__()
        W = b["width"]
        self.place = nn.Linear(4, W) if counted else None
        self.feel, self.did = nn.Linear(3, W), nn.Embedding(7, W)
        self.norms = nn.ModuleList([nn.RMSNorm(W, eps=b["norm_eps"]) for _ in range(b["layers"])])
        self.mixers = nn.ModuleList([M.FunctionalMamba3(b) for _ in range(b["layers"])])
        self.last, self.space = nn.RMSNorm(W, eps=b["norm_eps"]), S.Spatial()

    def begin(self, n):
        return tuple(m.initial(n) for m in self.mixers)

    def forward(self, moved, did, carry, place=None):
        x, out = self.feel(moved * 10) + self.did(did), []
        if self.place is not None:
            x = x + self.place(place)
        for norm, mixer, c in zip(self.norms, self.mixers, carry):
            y, c = mixer(norm(x), c)
            x = x + y
            out.append(type(c)(*(getattr(c, f).detach() for f in ("angle", "ssm", "k", "v"))))
        return self.last(x), tuple(out)


def lesson(kind, p, y, gain):
    pos, angle, _ = S.nll(p, y, True)
    if kind in ("likelihood", "counted"):
        return pos + angle
    where = gain * 0.5 * (p[..., :2] - y[..., :2]).square().sum(-1)
    still = torch.cat([p[..., :2].detach(), p[..., 2:]], -1)             # the uncertainty of the position, fitted to a mean that doesn't move
    if kind == "position":
        return where + S.nll(still, y, True)[0] + angle
    dot = p[..., 2] * y[..., 2].cos() + p[..., 3] * y[..., 2].sin()
    k = p[..., 7].expm1()
    return where + S.nll(still, y, True)[0] + (1 - dot) + math.log(2 * math.pi) + torch.special.i0e(k).log() + k * (1 - dot.detach())


def exam(net, data, level):
    """The held-out walks from their start: position and heading errors, by how far back the question goes."""
    net.eval()
    d, ids = data["dev"], data["dev_id"]
    felt = np.stack([senses.corrupt(x, level, [28439, *i]) for x, i in zip(d, ids.tolist())])
    place = sums(felt)
    with torch.no_grad():
        b, carry = [], net.begin(len(d))
        for a in range(0, CAP, T):
            h, carry = net(torch.as_tensor(felt[:, a:a + T]), torch.as_tensor(data["dev_did"][:, a:a + T]), carry, place[:, a:a + T])
            b.append(h)
        b, true, sensor = torch.cat(b, 1), torch.as_tensor(senses.reference(d)), torch.as_tensor(senses.reference(felt))
        out = {}
        for lag in LAGS:
            t = torch.arange(max(lag, 7), CAP, 4)
            p, y = S.mean(net.space(b[:, t], b[:, t - lag][:, :, None], torch.full((len(b), len(t), 1), lag))[:, :, 0]), S.relative(true[:, t], true[:, t - lag])
            q = S.relative(sensor[:, t], sensor[:, t - lag])
            m, turn = lambda v: float((v[..., :2] - y[..., :2]).norm(dim=-1).mean()), lambda v: float(torch.rad2deg(torch.atan2((v[..., 2] - y[..., 2]).sin(), (v[..., 2] - y[..., 2]).cos()).abs()).mean())
            out[lag] = dict(metres=m(p), degrees=turn(p), sensor=m(q), sensor_degrees=turn(q), still=float(y[..., :2].norm(dim=-1).mean()))
    net.train()
    return out


def main(kind, doses):
    torch.set_num_threads(int(os.environ.get("THREADS", 3)))
    data, rng, dice = walks(), np.random.default_rng(1), torch.Generator().manual_seed(1)
    torch.manual_seed(1)
    net = Traveller(cfg17()["belief"], kind == "counted")
    core = {id(p) for p in net.mixers.parameters()}
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) in core], lr=3e-4), dict(params=[p for p in net.parameters() if id(p) not in core], lr=1e-3)], betas=(0.9, 0.98), weight_decay=0.01)
    base, order, gain, tic, u = [g["lr"] for g in opt.param_groups], [], 1., time.time(), 0
    while u < doses * DOSE:
        if len(order) < 16:
            order = rng.permutation(len(data["train"])).tolist()
        w = [order.pop() for _ in range(16)]
        felt = torch.as_tensor(np.stack([senses.corrupt(data["train"][i], ("clean", "good", "poor")[rng.integers(3)], int(rng.integers(2 ** 31))) for i in w]))
        place = sums(felt)
        true, did, carry, past = torch.as_tensor(senses.reference(data["train"][w])), torch.as_tensor(data["train_did"][w]), net.begin(16), torch.zeros(16, CAP, 256)
        for a in range(0, CAP, T):
            h, carry = net(felt[:, a:a + T], did[:, a:a + T], carry, place[:, a:a + T])
            n = h.shape[1]
            past[:, a:a + n] = h.detach()
            ts = torch.arange(a, a + n).expand(16, n)
            lag = S.samples(ts, 14, dice)
            then, each = (ts[..., None] - lag).clamp(min=0), torch.arange(16)[:, None, None]
            p, y = net.space(h, past[each, then], lag), S.relative(true[:, a:a + n, None], true[each, then])
            if u == 0 and kind in ("position", "both"):                          # one constant: the position's gradients begin with AP1.7's size (Codex's rule)
                g = [torch.autograd.grad(f.mean(), p, retain_graph=True)[0][..., :2].square().mean().sqrt() for f in (S.nll(p, y, True)[0], 0.5 * (p[..., :2] - y[..., :2]).square().sum(-1))]
                gain = float(g[0] / g[1])
            ok = (ts > 0).float()[..., None]
            loss = (lesson(kind, p, y, gain) / 3 * ok).sum() / (ok.sum() * 14)
            for q, lr in zip(opt.param_groups, base):
                q["lr"] = lr * min(1, (u + 1) / 100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            u += 1
            if u % 250 == 0:
                print(f"{kind} {u}: lesson {float(loss):.3f}, {time.time() - tic:.0f} s", flush=True)
            if u % DOSE == 0:
                r = {level: exam(net, data, level) for level in ("poor", "clean")}
                (OUT / f"{kind}-{u // DOSE}.json").write_text(json.dumps(dict(gain=gain, **r)))
                print(f"{kind}, {u // DOSE} dose(s). Steps back: metres, degrees off (poor sensor): " + "  ".join(f"{l}: {v['metres']:.2f} {v['degrees']:.0f}" for l, v in r["poor"].items()), flush=True)


if __name__ == "__main__":
    with runtime():
        main(sys.argv[1], int(sys.argv[2])) if sys.argv[1] != "data" else walks()
