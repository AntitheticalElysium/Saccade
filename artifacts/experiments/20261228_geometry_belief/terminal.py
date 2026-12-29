"""A single spatial question before taking in the next observation. No optimization.
The checkpoint's own Eye and the ordinary unmodified one-step context advance once per real frame.
"""

import numpy as np, torch, time, json, sys, hashlib, gc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import admission as A
from admission import S, W, M, SP, forecast, HOME
from world import N, TR
import live
from same_records import fingerprint
import trust as T
import attribution as AT

assert Path(live.__file__).resolve().parent == N.A and live.M is M
FOLDER = N.OUT / "terminal"
FOLDER.mkdir(exist_ok=True)
ARMS = ["file", "off", "move", "trust", "both"]
MOODS = ("poor", "good", "clean")
PILOT = [(g, j) for j in (1, 5, 9, 13, 18, 22) for g in (2, 3, 4, 5)]
assert len(PILOT) == 24 and not (set(PILOT) & set(forecast.ORDER[:24]))


class History(live.Agent):
    def __init__(self, m, cfg, eye, steps, seed):
        super().__init__(m, cfg, SimpleNamespace(start=m.belief.memory_out.weight), eye, 1, steps, seed)

    def advance(self, frames, income, pos, asked, act):
        # Strip the actor's thought and decision. The inherited belief and eye do their ordinary work.
        m = self.model
        den, st = m.denoiser, self.memory
        t = st.t - self.blank
        tau = self.cfg["shortcut"]["context_signal"] / den.k_max
        one = torch.ones(1, 1, dtype=torch.long)
        self.code = one * M.shortcut_code(
            self.cfg["shortcut"]["context_signal"], den.k_max.bit_length() - 1, den.k_max
        )
        c = dict(
            reward=income[:, None].float(),
            terminated=one == 0,
            position=pos[:, None],
            felt=torch.cat([SP.motion(pos), asked], -1)[:, None],
            prev_action=self.command,
            first=(one == 1) & (t == 0),
            valid=one == 1,
            episode=one,
            world=one,
        )
        came = m.outcome.surprise(self.foreseen, c["reward"], c["terminated"])
        if t:
            den.place.settle(
                st,
                {k: c[k].expand(-1, 2) for k in ("reward", "terminated", "prev_action", "valid", "first")},
                1,
                came[:, 0],
            )
        if t % self.EVERY == 0:
            self.carry = (*self.carry[:-1], m.belief.recollection.past(st))
        p, v = m.perception.periphery(frames[:, None])
        before, after = m.record.scan(p, c["first"], self.record)
        assert torch.equal(before[:, 0], self.record)
        told = m.belief.memory(self.foreseen), before.to(p.dtype)
        x = M.context_noise(
            (p.float(), torch.zeros(1, 1, M.G, den.inp[1].in_features), v.float()), tau, self.dice["noise"]
        )
        st.rekey(den.place.fields, st.t)
        u = torch.rand((1, 1), dtype=torch.float64, generator=self.dice["gaze"])
        uniform = self.eye.all.centres[(u * len(self.eye.all.centres)).long()]
        fix = (
            uniform
            if t == 0
            else self.eye(
                x[0].to(p.dtype), x[2].to(p.dtype), told[1], self.command, told[0], u, c["position"]
            )
        )
        fix = fix.view(1, 1, 2)
        q = M.Percept(p, m.perception.sharp(M.crop(frames, fix[:, 0]))[:, None], v, fix)
        embed = m.belief.percept_embed(q, after)
        command = act[:, None]
        now, next_state, carry = self.believe(embed, c, command)
        place = den.place.run(st, q, {**c, "fixation": fix}, 0, now, came)
        values = (x[0], x[1] + tau * q.g.float(), x[2])
        kv = den.step(values, self.code, self.command, told, fix, self.cache, c["position"], place=place)[1]
        self.cache, self.record, st.t = den.commit(self.cache, kv), after[:, -1], st.t + 1
        self.command, self.foreseen, self.carry = command, next_state, carry
        return fix[:, 0], p[:, 0], bool((fix != uniform).any())


def helper(meta):
    ck = torch.load(N.ROOT / meta["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    return ck["fixation_controller"]


def names(meta, eye):
    return dict(
        state=meta["model"],
        frames=meta["frames"],
        eye=meta["eye_in_checkpoint"],
        mixture=float(eye.all.mixture.item()),
        h=forecast.history(),
        observer=N.sha(Path(live.__file__)),
        special=N.sha(Path(__file__)),
        cpu=meta["cpu"],
        formula=meta["formula"],
        density=N.sha(A.U.file(True, "joint", "interval", W.TAPE)),
        reducer=N.sha(N.OUT / "admission.so"),
        calibrator=N.sha(HOME / "trust_fit.json"),
        temporal=N.sha(W.L.path("time", W.TAPE)),
        compare=N.sha(W.W.E.files("correct", W.TAPE)),
    )


def build(k):
    net, cfg, meta = N.network(k)
    eye = live.Eye(net, cfg, helper(meta))
    spec = names(meta, eye)
    assert spec["mixture"] == float(bool(meta["eye_in_checkpoint"]))
    return (net, cfg, eye), spec


def cache_for(book, draws):
    clone = lambda q: q.expand(draws, *q.shape[1:])
    return dict(t=book["t"], kv=[tuple(clone(x) for x in row) for row in book["kv"]])


class Queries:
    def __init__(self, dataset, fit, g, j):
        d, c, *_ = dataset
        self.n = c["frames"].size(1)
        # Causal scan of earlier evidence. Use only the separate state, no weight or basis change in the world.
        self.body = A.prefix(fit, g, j, dataset)
        self.info = T.selected()[str(W.TAPE)]
        m = W.L.restore("time", W.TAPE)[0]
        params = W.CE.params(m, d, "correct", 0, W.W.TIMES[::8])
        mu = json.loads((HOME / "attribution.json").read_text())["fade"]
        self.states = AT.standalone(params, mu)[0]
        self.codes = params[0][0]
        self.stats = T.trace(self.states[None, W.W.TIMES[::8]], *params[2:])[0]
        self.readers = {}
        for name in ARMS:
            lookup = W.Shift("bare", d, self.n)
            lookup.route_code()
            lookup.at = self.n
            constant = {"file": 1.0, "off": 0.0, "move": 1.0}.get(name)
            self.readers[name] = A.add_weight(lookup, self.body, constant)

    def shifts(self, t):
        if t < 130:
            return torch.zeros(t, 2)
        field = self.states[t]
        proposed = self.codes[:t] @ field.mT
        evidence = T.features(self.stats[(t - 130) // 8].expand(t, -1), proposed, field[None])
        rate = T.readout(evidence, self.info)["selected"]
        return proposed * rate[:, None]

    def score(self, life, cam, seed, challenge=False, check=False):
        # Never called with the current frame, prompt, command, reward, or the current fixation.
        t = life.memory.t - life.blank
        assert life.cache["t"] == t and t > 0
        depth_mask = cam.clone()
        depth_mask[:, 12:336] = 4.0 if challenge else 0.0
        den = life.model.denoiser
        n = 4
        camera = depth_mask[:, None].expand(n, 1, -1)
        row = torch.full((n, 1), life.memory.t, dtype=torch.long)
        one = torch.ones_like(row)
        command = life.command.expand(n, 1)
        # Deliberately arbitrary current fixation. The physical prediction must not see it.
        fix = torch.full((n, 1, 2), 7 if challenge else 1, dtype=torch.long)
        old = cache_for(life.cache, n)
        told = (
            life.model.belief.memory(life.foreseen).expand(n, -1, -1, -1),
            life.record[:, None].expand(n, -1, -1, -1),
        )
        r = torch.Generator().manual_seed(42791 + seed * 1009 + t)
        a, b, v = (x.in_features for x in den.inp)
        noise = tuple(torch.randn(size, generator=r) for size in ((n, 1, M.N, a), (n, 1, M.G, b), (n, 1, v)))
        if challenge:
            noise[1].fill_(-1.7)
        levels = one * M.shortcut_code(0, den.k_max.bit_length() - 1, den.k_max)
        shift = self.shifts(t)
        states = []

        def read(world):
            run = M.PlaceRun(den.place, life.memory, one * 0, row, camera, world, one, life.memory.t)
            return den.step(noise, levels, command, told, fix, old, camera, place=run)[0][0][:, 0]

        for name in ARMS:
            reader = self.readers[name]
            if name in ("both", "move"):
                reader.xyz[t + life.blank, life.blank : t + life.blank, :2] = shift
            with (
                patch.object(M.PlaceStore, "candidates", reader.corrected),
                patch.object(M.AS.Recall, "apply", staticmethod(A.forward)),
            ):
                q = read(one)
            if check and name in ("file", "off"):
                reference = read(one if name == "file" else -one)
                assert torch.allclose(reference, q, rtol=1.0e-5, atol=1.0e-5), (reference - q).abs().max()
            states.append(q)
        return torch.stack(states)


def get(data, t):
    return (
        data["frames"][:, t],
        data["reward"][:, t],
        data["position"][:, t],
        data["felt"][:, t, -3:],
        data["action"][:, t],
    )


def same(a, b):
    assert a.memory.t == b.memory.t

    def gap(x, y):
        return float(abs(x.float() - y.float()).amax())

    out = {
        k: gap(getattr(a.memory, k), getattr(b.memory, k)) for k in (*a.memory.ROWS, "value", "key", "kin")
    }
    out["pred"] = gap(a.foreseen, b.foreseen)
    out["record"] = gap(a.record, b.record)
    out["cache"] = max(gap(p, q) for r, z in zip(a.cache["kv"], b.cache["kv"]) for p, q in zip(r, z))
    return out


def play_book(data, parts, times, seed, q, check=False):
    m, cfg, eye = parts
    life = History(m, cfg, eye, data["frames"].size(1), seed)
    if check:
        competitor = History(m, cfg, eye, data["frames"].size(1), seed)
        # AW settings add only the untrained observer. Its output is ignored.
        cfg2 = N.B.settings()
        torch.manual_seed(663)
        motor = N.B.MO.Motor(cfg2, sum(m.denoiser.place.fields.moments.values())).eval().requires_grad_(False)
        viewer = live.Agent(m, cfg2, motor, eye, 1, data["frames"].size(1), seed)
    rows = []
    looks = []
    changed = []
    result = {}
    for t in range(int(max(times)) + 1):
        if t in times:
            pred = q.score(life, data["position"][:, t], seed, check=check)
            if check:
                contrary = q.score(life, data["position"][:, t], seed, challenge=True)
                assert torch.allclose(pred, contrary, atol=1.0e-5, rtol=1.0e-5), abs(pred - contrary).max()
                result[f"present_input_gap_{t}"] = float(abs(pred - contrary).max())
        frames, income, pos, goal, action = get(data, t)
        focus, true, different = life.advance(frames, income, pos, goal, action)
        looks.append(focus.clone())
        changed.append(different)
        if t in times:
            rows.append((pred - true).square().mean((1, 3)))
        if check:
            old, _, _ = competitor.advance(frames, income, pos, goal, action)
            act, _, seen = viewer.step(frames, income, pos, goal, forced=action)
            assert torch.equal(seen, focus) and torch.equal(old, focus) and torch.equal(act, action), t
            if t in times:
                result[f"omitted_{t}"] = same(life, competitor)
                assert max(result[f"omitted_{t}"].values()) == 0.0
                result[f"agent_{t}"] = same(life, viewer)
                assert max(result[f"agent_{t}"].values()) < 0.0001, (t, result[f"agent_{t}"])
    return dict(
        errors=torch.stack(rows).numpy(),
        fix=torch.cat(looks).numpy(),
        variation=np.array(changed),
        checks=json.dumps(result),
    )


def sensors(g, j, mode, n):
    d, depth = W.schedule(g, j, mode, n)
    pose = torch.from_numpy(d["pose"][:, :n]).float()
    step = torch.zeros_like(pose)
    step[:, 1:, :2] = W.optics.rot(pose[:, 1:, :2] - pose[:, :-1, :2], -pose[:, :-1, 2])
    step[:, 1:, 2] = pose[:, 1:, 2] - pose[:, :-1, 2]
    c = {k: z[:, :n].clone() for k, z in N.record(g, j).items()}
    c["position"] = W.optics.pack(pose, torch.from_numpy(depth), step)
    c["felt"][..., :3] = step
    return d, c


@torch.no_grad()
def run(arm):
    test = arm == "check"
    parts, source = build(9 if test else 10)
    print("snapshot", source["frames"], source["eye"], source["mixture"], flush=True)
    header = json.dumps(source, sort_keys=True)
    sig = A.model()
    init = time.monotonic()
    jobs = [(10, 0)] if test else PILOT
    for g, j in jobs:
        times, kinds = (np.array([16, 65, 132, 152]), np.zeros((4, 81))) if test else W.panel_pairs(g, j)
        for m in ("poor",) if test else ([arm] if arm in MOODS else MOODS):
            dest = FOLDER / f"{g}-{j}-{m}.npz"
            if dest.exists() and not test:
                with np.load(dest) as now:
                    assert str(now["provenance"]) == header
                continue
            n = 160 if test else 1001
            dataset = sensors(g, j, m, n)
            q = Queries(dataset, sig, g, j)
            tic = time.monotonic()
            with S.active():
                out = play_book(dataset[1], parts, times, g * 24 + j + 419, q, test)
            assert np.isfinite(out["errors"]).all() and out["errors"].shape == (len(times), 5, 81)
            if test:
                verify = json.loads(out["checks"])
                print("reproduces", verify, flush=True)
                (HOME / "terminal_check.json").write_text(
                    json.dumps(
                        dict(
                            source=source,
                            steps=len(out["fix"]),
                            different=int(out["variation"].sum()),
                            present=verify,
                            resident=W.resident(),
                            elapsed=time.monotonic() - tic,
                        ),
                        indent=1,
                    )
                    + "\n"
                )
            else:
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.savez(
                        f, **out, times=times, kind=kinds, g=g, j=j, mode=m, provenance=header, labels=ARMS
                    )
                dest.with_suffix(".tmp").replace(dest)
            print(
                g,
                j,
                m,
                len(out["fix"]),
                round(out["variation"].mean(), 3),
                round(time.monotonic() - tic, 2),
                round(time.monotonic() - init, 1),
                W.resident(),
                flush=True,
            )
            N.D.shard.cache_clear()
            gc.collect()


if __name__ == "__main__":
    assert len(sys.argv) == 2 and sys.argv[1] in ["check", "all", *MOODS]
    run(sys.argv[1])
