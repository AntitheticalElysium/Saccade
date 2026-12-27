"""Two games exchange only pre-crop signals to a fixed eye, then act for themselves."""

from context import torch, DIR, TR, save, np
import classic, stage, panel, assay, live_scores
from play import Sight, Player
import time, sys


def redirect(plan, ended):
    d = len(ended) // 2
    assert len(plan) == len(ended) == d * 2 and ended.ndim == 1
    alive = ~(ended | ended.roll(d))
    shape = (-1,) + (1,) * (plan.ndim - 1)
    return torch.where(alive.view(*shape), plan.roll(d, dims=0), plan), alive


class Exchange(Sight):
    def __init__(self, m, ck, learned, n):
        super().__init__(m, ck, "intent", learned)
        self.ended = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.records = []

    def choose(self, prev, pos, source, mem, belief, plan, u, clock):
        here = super().choose(prev, pos, source, mem, belief, plan, u, clock)
        other, active = redirect(plan, self.ended)
        there = super().choose(prev, pos, source, mem, belief, other, u, clock)
        eligible = active & (clock > 0)
        self.records.append(torch.stack([eligible, here != there]))
        return there


class Intervention(Player):
    def advance(self, rgb, reward, done, pos, **kw):
        self.sight.ended |= done
        return super().advance(rgb, reward, done, pos, **kw)


@torch.no_grad()
def run(tag, batches, n, selector):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.85)
    cfg, m, nets, ck = panel.read(tag)
    ident = TR.file_sha256(DIR / tag / "actors.pt")
    policy = stage.checkpoint(DIR / tag / (selector + ".pt"))
    assert policy["model"] == ident and batches > 0 and n == 16
    base = DIR / tag / f"classic_{n}"
    clock = time.monotonic()
    sim = classic.simulator(n)
    eye = ck["fixation_controller"]
    channels = ["exchanged"]
    if eye["served_version"] == 0:
        channels.append("shadow")
    for b in range(batches):
        tape = classic.keys(sim[1], b, n)
        for role in channels:
            dest = base / f"carry_{role}_{b}.npz"
            ref = base / f"carry_{'intent' if role == 'exchanged' else 'predictive'}_{b}.npz"
            with np.load(ref) as reference:
                assert str(reference["parent"]) == ident and int(reference["seed"]) == b
                if role == "exchanged":
                    assert str(reference["chooser"]) == selector
                initial = reference["gaze"][:, 0]
            if dest.is_file():
                with np.load(dest) as exists:
                    assert str(exists["parent"]) == ident and str(exists["chooser"]) == selector
                continue
            if role == "exchanged":
                gaze = Exchange(m, ck, policy, n)
                cls = Intervention
            else:
                assert eye["served_version"] == 0 and eye["version"] > 0
                gaze = Sight(m, ck, "predictive")
                # The discarded policy is a local, inference-only callable.
                # No controller, log, or checkpoint is updated.
                view = {**eye, "published": eye["candidate"], "served_version": eye["version"]}
                gaze.predictive = assay.eye({"fixation_controller": view}, gaze.device)
                cls = Player
            agent = cls(m, cfg, nets["carry"], gaze, n, classic.H, seed=3998 + b, entries=8192)
            x = classic.trial(sim, tape[0], tape[1:], controller=agent, verify=(b == 0))
            np.testing.assert_array_equal(x["gaze"][:, 0], initial)
            extra = {}
            if role == "exchanged":
                logs = torch.stack(gaze.records, -1).cpu().numpy()
                alive = x["valid"] & np.roll(x["valid"], n // 2, axis=0)
                alive[:, 0] = False
                np.testing.assert_array_equal(alive, logs[0])
                assert not logs[1][~alive].any()
                extra = {"both": alive, "different": logs[1]}
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(
                    f,
                    **x,
                    **extra,
                    parent=ident,
                    chooser=selector,
                    seed=b,
                    actual_eye=eye["served_version"],
                    candidate=eye["version"],
                    control=np.asarray(agent.errors),
                )
            dest.with_suffix(".tmp").replace(dest)
            print(
                b,
                role,
                round(time.monotonic() - clock, 1),
                round(torch.cuda.max_memory_allocated() / 2**30, 3),
                flush=True,
            )
            del agent, gaze


def score(tags, batches, n):
    readings = {}
    for tag in tags:
        folder = DIR / tag / f"classic_{n}"
        channels = ["intent", "exchanged"]
        if (folder / "carry_shadow_0.npz").exists():
            channels.extend(["predictive", "shadow"])
        anchor = set()
        rows = {}
        for role in channels:
            all_ = []
            for b in range(batches):
                with np.load(folder / f"carry_{role}_{b}.npz") as x:
                    assert int(x["seed"]) == b
                    anchor.add(str(x["parent"]))
                    s = live_scores.stats(x)
                    if role == "exchanged":
                        s.update(switch=x["different"].sum(1), exposed=x["both"].sum(1))
                    if role == "shadow":
                        assert x["actual_eye"] == 0
                    all_.append(s)
            rows[role] = {k: np.concatenate([r[k] for r in all_]) for k in all_[0]}
        assert len(anchor) == 1
        readings[tag] = rows
    pairs = np.arange(batches * n).reshape(batches, 2, n // 2)
    cluster = np.broadcast_to(pairs[:, :1, :], pairs.shape).flatten()
    results = dict(starts=batches * n, clusters=len(np.unique(cluster)), agents=tags)
    assert all(sorted(row) == sorted(channels) for row in readings.values())
    data = {
        a: {k: np.mean([r[a][k] for r in readings.values()], 0) for k in readings[tags[0]][a]} for a in channels
    }

    def average(v):
        return live_scores.estimate([v], cluster)[0]

    for a, b in [("intent", "exchanged"), ("shadow", "predictive")]:
        if a not in data:
            continue
        results[a] = average(data[a]["reward"])
        results[b] = average(data[b]["reward"])
        results[a + "_minus_" + b] = {k: average(v - data[b][k]) for k, v in data[a].items()}
    cond = data["exchanged"]
    assert (cond["switch"] <= cond["exposed"]).all()
    results["exchanged_fraction"] = cond["switch"].sum() / cond["exposed"].sum()
    results["steps"] = average(cond["exposed"])
    save((tags[0] if len(tags) == 1 else "pooled") + f"_exchange_{batches * n}", results)
    for k, d in results.items():
        if not isinstance(d, dict):
            print(k, d)
        else:
            print(k, d["reward"])


def test():
    p = torch.arange(16 * 8).reshape(16, 1, 8, 1).float()
    done = torch.zeros(16, dtype=torch.bool)
    for i in range(17):
        q, active = redirect(p, done)
        assert torch.equal(redirect(q, done)[0], p)
        assert torch.equal(q[active], p[active.roll(8).nonzero().flatten().add(8).remainder(16)])
        assert torch.equal(q[~active], p[~active])
        if i < 16:
            done[(i * 7) % 16] = True
    assert not torch.cuda.is_initialized()
    print("paired involution, mixed endings and independent observations passed")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "test":
        test()
    elif cmd == "score":
        score(sys.argv[2].split(","), *map(int, sys.argv[3:]))
    else:
        assert cmd == "live"
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
