"""An observation-only alternative to the relative-motion lesson. Joins the frozen CPU study only."""

import json
import sys
import time
from unittest.mock import patch
from base29 import HERE, RUN, torch, np, save, sha, GPU
import belief29 as B
from core29 import section, load
import positive29 as A
import metric29 as M

assert not GPU


def train_data(records):
    # No uncorrupted copy on a noisy training walk. Do not call the reference-motion loader A.data.
    parts = [{k: t[j, :960] for k, t in load(g, m, seed).items()} for g, j, m, seed in records]
    return {k: torch.stack([a[k] for a in parts]) for k in parts[0]}


@torch.no_grad()
def sensor(pairs):
    # Weighted normal matrix. trace = total/(total+.08), as in alignment.compare.
    scan = pairs[..., :84].unflatten(-1, (3, 2, 14))[..., 1, :].float()
    mass = torch.expm1(scan[..., 0])
    w = mass / (mass + 0.08)
    xx, xy = scan[..., 8], scan[..., 9]
    matrix = torch.stack((xx, xy, xy, w - xx), -1).unflatten(-1, (2, 2))
    a, q = torch.linalg.eigh(matrix)
    a = a.clamp_min(0)
    v = (q.mT @ scan[..., 11:13, None]).squeeze(-1) / a.clamp_min(1.0e-5)
    return a, q, v


def direction_score(x, sig, teacher):
    a, q, v = teacher
    y = (q.mT @ x[..., None, :, None]).squeeze(-1)
    s = sig[..., None, None]
    raw = 0.5 * s.log() + 2.5 * torch.log1p((v - y).square() / (4 * s))
    return (raw * a).sum(-1).mean(-1)


def earlier(data, update):
    s = data["selected"].long()
    field = update.prior()
    b, length = field.shape[:2]
    t = torch.arange(update.path.shape[1] - length, update.path.shape[1])
    # Use exactly the memory question, issued *before* the observation at t.
    key = B.clock(s) - B.clock(t)[None, :, None]
    world = key @ field.mT
    x = B.rot(world, -data["pose"][..., 2:3])
    w = torch.arange(b)[:, None, None]
    sig = update.path[:, (t - 1).clamp_min(0), None] - update.path[w, s]
    return x, sig.clamp_min(0) + 1.0e-4


def train(head, opt, records):
    obs = train_data(records)
    h = B.initial(len(records), "cpu", 0)
    v = torch.zeros(len(records), 64, 256)
    rows = []
    for start in range(0, 960, 64):
        x = section(obs, start, start + 64)
        u = head.predict(h, x, head.encode(x, start), v)
        d, s = earlier(x, u)
        error = direction_score(d, s, sensor(x["pairs"])).mean()
        h = u.after()
        opt.zero_grad(set_to_none=True)
        (error * 0.01).backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        rows.append([float(error.detach()), float(norm), float(u.risk.detach().mean())])
    return np.mean(rows, axis=0)


def validate():
    torch.manual_seed(910)
    with patch.object(B, "clock", M.ORG):
        head = M.build("period")("local")
        torch.nn.init.normal_(head.change[-1].weight, std=0.018)
        sh = train_data([(10, 3, "poor", 28439), (10, 4, "good", 28439)])
        carry = B.initial(2, "cpu", 0)
        ref = []
        for start in (0, 64, 128):
            x = section(sh, start, start + 64)
            u = head.predict(carry, x, head.encode(x, start), torch.zeros(2, 64, 256))
            carry = u.after()
            d, s = earlier(x, u)
            a, b = u.query()
            ids = x["selected"].long().flatten(0, 1)
            row = torch.arange(len(ids))[:, None]
            goal = B.rot(a[row, ids].reshape_as(d), -x["pose"][..., 2:3])
            ref.extend(
                [
                    float((d - goal).abs().max().detach()),
                    float((s - b[row, ids].reshape_as(s)).abs().max().detach()),
                ]
            )
        assert max(ref) < 1.0e-5, ref

        # Changing every future grade and the current evidence cannot change the present forecast
        def cut(which):
            y = section(sh, 64, 128)
            y = {k: v.clone() for k, v in y.items()}
            if which:
                y["pairs"][:, 17:] = 0
                y["body"][:, 17:] = 0
                y["pose"][:, 18:] = 0
            a = head.predict(
                B.initial(2, "cpu", 0),
                section(sh, 0, 64),
                head.encode(section(sh, 0, 64), 0),
                torch.zeros(2, 64, 256),
            )
            z = head.predict(a.after(), y, head.encode(y, 64), torch.zeros(2, 64, 256))
            return earlier(y, z)

        real = cut(False)
        fake = cut(True)
        blinded = [float((x[:, :18] - y[:, :18]).detach().abs().max()) for x, y in zip(real, fake)]
        assert max(blinded) < 1.0e-6
        assert float((real[0][:, 18:] - fake[0][:, 18:]).abs().max().detach()) > 0
    # Synthetic wall, full measurement, no visibility. Stored channel values reflect the same normalization.
    obs = torch.zeros(3, 3, 2, 14)
    w = 1.0 / 1.08
    obs[:2, :, 1, 0] = np.log(2.0)
    obs[0, :, 1, 8] = w
    obs[1, :, 1, 8] = 0.6 * w
    obs[0, :, 1, 11] = w * 0.22
    obs[1, :, 1, 11] = 0.6 * w * 0.22
    obs[1, :, 1, 12] = 0.4 * w * (-0.32)
    row = sensor(obs.flatten(1))
    y = torch.zeros(3, 2, requires_grad=True)
    var = torch.ones(3) * 0.019
    g = torch.autograd.grad(direction_score(y, var, row).sum(), y)[0]
    assert g[0, 0] < 0 and g[0, 1] == 0 and g[1, 0] < 0 and g[1, 1] > 0 and (g[2] == 0).all()
    a, q, v = row
    angle = torch.tensor(0.845)
    r = B.rot(torch.eye(2), angle).T
    basis = (a, r @ q, v)
    changed = torch.autograd.grad(direction_score(B.rot(y, angle), var, basis).sum(), y)[0]
    same = float((changed - g).abs().max())
    assert same < 1.0e-5
    print("Tests", ref, blinded, g.tolist(), same, flush=True)
    return dict(query=max(ref), causal=max(blinded), directions=g.numpy(), rotation=same)


def votes():
    out = dict()
    for m in ("good", "poor", "clean"):
        logs = []
        for j in range(0, 24, 4):
            obs, true = A.data([(20, k, m, 28439) for k in range(j, j + 4)], "all")
            b, t = true.shape[:2]
            dates = torch.arange(t)[None, :, None]
            seq = torch.arange(b)[:, None, None]
            s = obs["selected"].long()

            def ask(p):
                return B.rot(p[seq, s, :2] - p[:, :, None, :2], -p[..., 2:3])

            target = ask(true) - ask(obs["pose"])
            d = torch.zeros_like(target, requires_grad=True)
            lab = sensor(obs["pairs"])
            var = torch.full_like(target[..., 0], 0.01)
            cost = direction_score(d, var, lab)
            alt = direction_score(target, var, lab)
            slope = torch.autograd.grad(cost.sum(), d)[0]
            angle = (slope * target).sum(-1)
            stats = []
            for s0, s1 in ((5, 64), (65, 960)):
                mask = (dates - s >= s0) & (dates - s <= s1) & (lab[0].sum((-2, -1)) > 0)
                y = torch.stack(
                    [
                        mask.float(),
                        (angle < 0).float(),
                        (cost > alt).float(),
                        angle,
                        cost - alt,
                        target.norm(dim=-1),
                    ],
                    -1,
                )
                stats.append((y.detach() * mask[..., None]).sum((1, 2)))
            logs.append(torch.stack(stats, 1))
        matrix = torch.cat(logs)
        totals = matrix.sum(0)
        stats = totals[:, 1:] / totals[:, :1]
        out[m] = dict(count=totals[:, 0], means=stats, walk=matrix)
        print(m, stats, flush=True)
    return out


def fit(seed):
    name = f"surfaces_{seed}"
    spec = A.SPEC
    plan = dict(
        seed=seed,
        spec=spec,
        code={
            k: sha(HERE / k)
            for k in (
                "positive29.py",
                "metric29.py",
                "observation29.py",
                "belief29.py",
                "stats.json",
                "surfaces29.py",
            )
        },
        fit=[],
        trace={},
    )
    tic = time.monotonic()
    torch.manual_seed(seed)
    with patch.object(B, "clock", M.ORG):
        head = M.build("period")("local")
        opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
        for j, rows in enumerate(A.ordering(spec), 1):
            v = train(head, opt, rows)
            assert np.isfinite(v).all()
            plan["fit"].append(v)
            if j % 10 == 0:
                print(seed, j, v, round(time.monotonic() - tic, 1), flush=True)
            if j % 40 == 0:
                hold = plan["trace"][str(j)] = A.assess(head, "all")
                print(
                    "hold", j, [(k, x["all"]["mean"][-1].round(4)) for k, x in hold.items()], flush=True
                )
                save(name, plan)
                torch.save(head.state_dict(), RUN / (name + ".pt"))
    before = json.loads((HERE / f"phase_period_{seed}.json").read_text())
    assert before["spec"] == spec and before["start"] == seed
    for mode in ("clean", "poor", "good"):
        old = before["trace"]["120"][mode]["all"]["mean"][-1]
        now = plan["trace"]["120"][mode]["all"]["mean"][-1]
        assert abs(old[0] - now[0]) < 1.0e-6
        print("previous and current", seed, mode, old[1], now[1], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        save("surface_checks", dict(code=sha(__file__), proof=validate(), direction=votes()))
    else:
        assert json.loads((HERE / "surface_checks.json").read_text())["code"] == sha(__file__)
        for key in sys.argv[1:]:
            fit(int(key))
