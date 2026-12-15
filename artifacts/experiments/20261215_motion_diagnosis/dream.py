"""Independent self-fed AP1 paths, plus paired one-time repairs. Scoring labels never drive decisions."""

import sys
import time
import json
from importlib import import_module
import numpy as np
import torch
from .lib import init, OUT, PARTS, P, Q, old, live, M, D, save, combine, reward, DELTA, BASE
from .probe import Tap, Reader
from .action import inputs
from .head import load

R = import_module(BASE + "20261212_shared_dream_motion.rollouts")
names = ("native", "address", "visual", "error", "mode", "delay", "inside")


class Later(M.PlaceStream):
    def read(self, pos, ts, uid, fix):
        assert self.waiting
        self.arguments = (pos, ts, uid, fix)

    def __call__(self, i, x):
        if self.waiting:
            assert i < 6 and self.capture is None
            return x
        return super().__call__(i, x)

    def choose(self, mod, args, out):
        if not self.waiting:
            return
        self.waiting = False
        pos, ts, uid, fix = self.arguments
        if self.brain is not None:
            chosen, self.prob = self.brain.point(self.tap.encode(out[0]), self.action[:, 0])
            pos.copy_(self.last + chosen[:, None])
        super().read(pos, ts, uid, fix)


def later(w, tap, net, st, c, t, step, rng):
    bank = st.bank
    bank.__class__ = Later
    bank.waiting = True
    bank.action = c["prev_action"][:, t : t + 1]
    bank.brain = net
    bank.tap = tap
    bank.last = st.xy
    handle = w.den.blocks[5].register_forward_hook(bank.choose)
    try:
        result = w.generate(st, c, t, step, rng)
        assert not bank.waiting and torch.equal(st.xy, bank.frame[0])
        return result
    finally:
        handle.remove()
        bank.__class__ = M.PlaceStream


def rekey(st, pos):
    # Only the just committed address changes. Pending values, outcome, image, recurrent states are untouched.
    bank = st.bank
    st.xy = pos
    bank.frame = (pos, *bank.frame[1:])
    bank.seen = bank.seen.clone()
    bank.seen[:, -1, 2:] = pos[:, 0]
    writes, uid = bank.pending[-1]
    bank.pending[-1] = (
        [(bank.mem.feature(i, bank.mem.location.phase(pos)), v, w) for i, (_, v, w) in enumerate(writes)],
        uid,
    )


def next_lp(w, s, a):
    return w.motion(s.p[:, 0].float(), s.v[:, 0].float(), a[:, 0])[0].float()


def score_obs(w, c, t, out, pp, z0, xy, newxy, archive, known, truth, origin):
    p, z, rgb, signals, nll = out
    a, b, conf = live.measured(pp, p, z0, z)
    truth_rgb = R.factual_rgb(c["frames"][:, t])
    err = (truth_rgb - rgb).square().mean(-1)
    pred = z.argmax(-1)
    return dict(
        tok=a,
        cls=b,
        conf=conf,
        nll=nll,
        stop=signals[2][:, 0],
        reward=signals[1][:, 0],
        fix=signals[0][:, 0],
        step=(newxy - xy)[:, 0],
        pose=newxy[:, 0] + origin,
        rgb=err.mean(1),
        archive_mse=(err * archive).sum(1),
        archive_correct=((pred == known) & archive).sum(1),
        actual_correct=(pred == truth).sum(1),
    ), z


def validate(d, seed, panel):
    a = dict(np.load(Q.ROOT / f"dream_{seed}_{panel}.npz"))
    idx = (a["driver"] == "native") & (a["policy"] == "sample")
    for key, k in [
        ("native_step", "step"),
        ("native_fix", "fix"),
        ("native_stop", "ended"),
        ("native_tok", "native_tok"),
        ("native_cls", "native_cls"),
        ("native_nll", "native_reward"),
        ("native_actual_correct", "native_correct"),
        ("native_conf", "native_conf"),
        ("episode", "episode"),
    ]:
        if not np.array_equal(d[key], a[k][idx]):
            raise ValueError((key, panel, int((d[key] != a[k][idx]).sum())))
    # This implementation reduces 63 FP32 errors on GPU. The archival scorer
    # reduces the same errors in NumPy. All categorical and NLL fields above must match exactly.
    np.testing.assert_allclose(d["native_rgb"], a["native_rgb"][idx], atol=1.0e-7, rtol=1.0e-6)
    return True


@torch.no_grad()
def run(seed, diagnostic=None):
    w = init(seed)
    tap = Tap(w)
    net = load(w)
    reader = Reader(seed)
    corr = P.World(seed, "correction")
    extra = diagnostic is not None
    panel_names = ["extra"] if extra else ["ordinary", "load", "replicate"]
    B, horizon, prefix = (8, 15, "extra") if extra else (4, 32, "roll")
    directions = torch.as_tensor(DELTA, device="cuda")
    for panel in panel_names:
        dest = OUT / f"{prefix}_{seed}_{panel}.npz"
        if dest.exists():
            continue
        spec = dict(split="dev") if extra else json.load(open(old.ORIG / "panels.json"))["panels"][panel]
        eps = {e.key: e for e in D.load_split(w.cfg)[spec["split"]]}
        items = (
            json.load(open(OUT / "extra_games.json"))
            if extra
            else sorted(
                spec["items"][:32] if panel == "ordinary" else spec["items"], key=lambda r: r["length"]
            )
        )
        pos, tiles, offset = old.P.raw_labels(spec["split"])
        parts = []
        for left in range(0, len(items), B):
            part = PARTS / f"{prefix}_{seed}_{panel}_{left:02d}.npz"
            if part.exists():
                parts.append(dict(np.load(part)))
                continue
            start = time.monotonic()
            batch = items[left : left + B]
            games = [eps[x["key"]] for x in batch]
            warm = 96 if extra else (128 if panel == "ordinary" else min(r["length"] for r in batch) - 32)
            offsets = np.array([r["offset"] for r in batch]) if extra else np.zeros(B, int)
            c = live.gather(w, games, offsets.tolist(), warm + horizon, old.seedof(panel, left, "fix"))
            c["first"][:, 0] = True
            base = w.prefix(c, warm, old.seedof(panel, left, "warm"))
            print(seed, panel, left, "warm", warm, round(time.monotonic() - start, 1), flush=True)
            roots = np.array([offset[e.shard, e.slot] for e in games])
            origin = torch.as_tensor(pos[roots].astype(int), device="cuda")
            roots = roots + offsets
            if extra:
                diagnostic_copy = diagnostic(w, c, warm, left)
            archives = [R.Archive(pos[r : r + warm].astype(int), tiles[r : r + warm]) for r in roots]
            states = {name: base.fork() for name in names}
            classes = {name: w.reader(base.p[:, 0].float(), base.v[:, 0].float()) for name in names}
            data = {}

            def put(k, x):
                a = x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
                assert len(a) == B, (k, a.shape)
                data.setdefault(k, []).append(a)

            triggered = np.zeros(B, bool)
            active_forks = []
            for h in range(horizon):
                t = warm + h
                rng = old.seedof(panel, left, 0, h, "dream")
                a = c["prev_action"][:, t : t + 1]
                actual = c["position"][:, t : t + 1] - c["position"][:, t - 1 : t]
                truepos = pos[roots + t].astype(int)
                if extra:
                    view = np.stack([p + u.offset for u, p in zip(archives, truepos)])
                    valid = ((view >= 0) & (view < 64)).all(2)
                    unseen = (
                        np.asarray(
                            [
                                [tuple(location) not in u.seen for location in cells]
                                for u, cells in zip(archives, view)
                            ]
                        )
                        & valid
                    )
                    put("unseen", unseen.sum(1))
                target, archive = zip(*[u.score_at(v, t) for u, v in zip(archives, truepos)])
                archive = torch.tensor(np.stack(archive), device=w.device)
                target = torch.tensor(np.stack(target), device=w.device)
                truth = torch.tensor(tiles[roots + t, :63].astype(int), device=w.device)
                for k, y in dict(
                    h=[h + 1] * B,
                    episode=[e.key for e in games],
                    actual=actual[:, 0],
                    action=a[:, 0],
                    real_pos=truepos,
                    archive=archive.sum(1),
                    r=c["reward"][:, t],
                    end=c["terminated"][:, t],
                ).items():
                    put(k, y)
                # Evaluate the blind trace before the sampled step or place.read.
                native = states["native"]
                if extra:
                    diagnostic_copy(w, native, a, h, actual, put)
                mem = inputs(w, native)
                hh, cam, p, v = tap.evaluate(native.p, mem, native.cache, c["fixation"][:, t : t + 1], a, rng)
                put("prob", reader(hh, mem[0], native.p, a))
                put("blind_cam", cam)
                put("six_on_native", net.point(hh[:, 0, 6], a[:, 0])[0])
                put("mode_on_native", w.motion.protos[next_lp(w, native, a).argmax(1)].long())
                trigger = None
                for name in ("native", "error", "mode", "delay", "inside"):
                    if name == "native":
                        before = native.fork()
                        before_xy = before.xy
                        before_periphery = before.p[:, 0].float()
                        before_class = classes["native"]
                    st = states[name]
                    xy = st.xy
                    put(name + "_mean", reward(w, st.belief))
                    if name in ("mode", "delay"):
                        step = w.motion.protos[next_lp(w, st, a).argmax(1)].long()[:, None]
                    elif name == "inside":
                        step = torch.zeros_like(xy)
                    else:
                        step = w.sampled_step(st, a, old.seedof(panel, left, 0, h, "motion"))
                    pp = st.p[:, 0].float()
                    if name in ("delay", "inside"):
                        out = later(w, tap, net if name == "inside" else None, st, c, t, step, rng)
                    else:
                        out = w.generate(st, c, t, step, rng)
                    if name == "native":
                        visible, _, conf = live.measured(pp, out[0], classes[name], out[1])
                        trigger = conf & ~triggered & ~(DELTA[visible] == step[:, 0].cpu().numpy()).all(1)
                        triggered |= trigger
                        put("trigger", trigger)
                        put("trigger_seen", triggered.copy())
                        assigned = step.clone()
                        alternative = directions[torch.as_tensor(visible, device=w.device)][:, None]
                        primary = out
                    if name == "error" and h == 0:
                        assert torch.equal(out[0], primary[0])
                        # Inject a single wrong committed shift from the empirical support with no change of image.
                        atoms = w.motion.protos.long()
                        source = (assigned == atoms[None]).all(-1).long().argmax(1)
                        bad = atoms[(source + 1) % len(atoms)][:, None]
                        rekey(st, xy + bad)
                        assert (st.xy != states["native"].xy).any(-1).all()
                    row, classes[name] = score_obs(
                        w, c, t, out, pp, classes[name], xy, st.xy, archive, target, truth, origin
                    )
                    for k, y in row.items():
                        put(name + "_" + k, y)
                    if extra:
                        newly = torch.as_tensor(unseen, device=w.device)
                        put(name + "_unseen_hit", ((out[1].argmax(-1) == truth) & newly).sum(1))
                    if name == "native":
                        native_row = dict(row, mean=data["native_mean"][-1])
                # A fresh whole-batch fork per trigger time. Score only triggering lanes, never
                # carry numerical effects of a different lane's changed donor shapes into a later root.
                if trigger.any():
                    active_forks.append(
                        (
                            h,
                            trigger.copy(),
                            {"visual": before, "address": native.fork()},
                            {"visual": before_class, "address": before_class},
                        )
                    )
                for kind in ("address", "visual"):
                    composite = {
                        k: (v.cpu().numpy() if torch.is_tensor(v) else v).copy()
                        for k, v in native_row.items()
                    }
                    for start_h, keep, pair, lastcls in active_forks:
                        trial = pair[kind]
                        if start_h == h:
                            if kind == "address":
                                assert torch.equal(trial.p[:, 0].float(), primary[0])
                                xy0 = before.xy
                                rekey(
                                    trial,
                                    torch.where(
                                        torch.as_tensor(keep[:, None, None], device="cuda"),
                                        xy0 + alternative,
                                        trial.xy,
                                    ),
                                )
                                trial_row = dict(native_row)
                                trial_row.update(step=(trial.xy - xy0)[:, 0], pose=trial.xy[:, 0] + origin)
                                lastcls[kind] = primary[1]
                            else:
                                assert torch.equal(
                                    assigned,
                                    corr.sampled_step(trial, a, old.seedof(panel, left, 0, h, "motion")),
                                )
                                alt = corr.generate(trial, c, t, assigned, rng, fixed=primary[3])
                                trial_row, lastcls[kind] = score_obs(
                                    corr,
                                    c,
                                    t,
                                    alt,
                                    before_periphery,
                                    lastcls[kind],
                                    before_xy,
                                    trial.xy,
                                    archive,
                                    target,
                                    truth,
                                    origin,
                                )
                        else:
                            xy0 = trial.xy
                            p0 = trial.p[:, 0].float()
                            avg = reward(w, trial.belief)
                            d = w.sampled_step(trial, a, old.seedof(panel, left, 0, h, "motion"))
                            alt = w.generate(trial, c, t, d, rng)
                            trial_row, lastcls[kind] = score_obs(
                                w, c, t, alt, p0, lastcls[kind], xy0, trial.xy, archive, target, truth, origin
                            )
                            trial_row["mean"] = avg
                        for k, v in trial_row.items():
                            composite[k][keep] = (v.cpu().numpy() if torch.is_tensor(v) else v)[keep]
                    for k, v in composite.items():
                        put(kind + "_" + k, v)
            out = {k: np.concatenate(v) for k, v in data.items()}
            save(part, **out)
            parts.append(out)
            print(
                seed,
                panel,
                left + B,
                "of",
                len(items),
                round(time.monotonic() - start, 1),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
        joined = combine(parts)
        if extra:
            assert len(joined["h"]) == 192 * horizon
            np.testing.assert_array_equal(
                joined["sub_source_hit"][:, 0], (joined["native_step"] == joined["actual"]).all(1)
            )
        else:
            validate(joined, seed, panel)
        save(dest, **joined)
        print("verified", dest, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
