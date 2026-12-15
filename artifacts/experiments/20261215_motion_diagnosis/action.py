"""Fork command at the final observed frame and exercise same-noise alternatives."""

import sys
import time
import json
import torch
import numpy as np
from .lib import init, OUT, PARTS, P, old, live, T, M, D, save, combine, align, reward
from .probe import Tap, Reader


def observe(w, c, seed):
    st = w.prefix(c, 39, seed)
    m = w.m
    with T.autocast(w.device, w.cfg):
        obs = m.perception(c["frames"][:, 39:40], c["fixation"][:, 39:40])
        fix = obs.fix
        st.xy = c["position"][:, 39:40]
        st.bank.read(st.xy, c["ts"][:, 39:40], c["episode"][:, 39:40], fix)
        st.cache = M.context_pass(
            w.den,
            obs.parts(),
            c["prev_action"][:, 39:40],
            (m.belief.memory(st.belief), st.rec[:, None]),
            fix,
            st.cache,
            w.cfg,
            torch.Generator(device="cuda").manual_seed(seed + 39),
            place=st.bank,
        )
        _, after = m.record.scan(m.record.input(obs.p), c["first"][:, 39:40], st.rec)
        embedding = m.belief.percept_embed(obs, after)
        st.rec = after[:, 0]
        st.p = obs.p
        st.v = obs.v

    def command(a):
        branch = st.fork()
        with T.autocast(w.device, w.cfg):
            y, branch.carry = m.belief(
                m.belief.tokens(embedding, c["reward"][:, 39:40], c["terminated"][:, 39:40], a),
                branch.carry,
                backend="contiguous",
            )
            branch.belief = y[:, 1:2]
        return branch

    return command


def inputs(w, st):
    with T.autocast(w.device, w.cfg):
        return w.m.belief.memory(st.belief), st.rec[:, None]


def trace(w, tap, read, branch, action, fix, s, with_probe=True, place=None):
    mem = inputs(w, branch)
    h, cam, p, v = tap.evaluate(branch.p, mem, branch.cache, fix, action, s, place=place)
    tok, cls, conf = align(w, p, v, branch.p, branch.v)
    d = dict(
        phase=cam,
        tok=tok,
        cls=cls,
        conf=conf,
        kind=w.reader(p[:, 0].float(), v[:, 0].float()).argmax(-1).byte(),
    )
    if with_probe:
        d["prob"] = read(h, mem[0], branch.p, action)
    return d, p


def main(seed, stop=192):
    torch.set_num_threads(2)
    with torch.no_grad():
        return run(seed, stop)


def run(seed, stop):
    dest = OUT / f"actions_{seed}.npz"
    if dest.exists():
        return
    w = init(seed)
    tap = Tap(w)
    reader = Reader(seed)
    cor = P.World(seed, "correction")
    by = {e.key: e for e in D.load_split(w.cfg)["dev"]}
    cases = json.load(open(OUT / "roots.json"))["roots"]
    truth = dict(np.load(OUT / "engine.npz"))
    expected = set(json.load(open(OUT / f"probe_{seed}.json"))["episodes"])
    assert not expected & {r["ep"] for r in cases}
    tick = time.monotonic()
    allparts = []
    for left in range(0, stop, 12):
        part = PARTS / f"actions_{seed}_{left:03d}.npz"
        if part.exists():
            allparts.append(dict(np.load(part)))
            continue
        sub = cases[left : left + 12]
        n = len(sub)
        c = live.gather(
            w, [by[r["ep"]] for r in sub], [r["t"] - 39 for r in sub], 44, old.seedof("fork", left, "fix")
        )
        fn = observe(w, c, old.seedof("fork", left, "context"))
        action = torch.as_tensor(truth["actions"][left : left + n].astype("int64"), device=w.device)
        for i, r in enumerate(sub):
            assert int(c["prev_action"][i, 40]) == r["recorded"]
        branches = [fn(action[:, j, :1]) for j in range(6)]
        entries = {}

        def put(k, x):
            if torch.is_tensor(x):
                x = x.cpu().numpy()
            entries.setdefault(k, []).append(np.asarray(x))

        for j, st in enumerate(branches):
            a = action[:, j, :1]
            for which, value in [
                ("prev_action", action[:, j]),
                ("reward", torch.as_tensor(truth["reward"][left : left + n, j], device=w.device)),
                ("terminated", torch.as_tensor(truth["end"][left : left + n, j], device=w.device)),
            ]:
                c[which][:, 40:] = value
            c["action"][:, 39:43] = action[:, j]
            c["action"][:, 43] = 0
            fix = c["fixation"][:, 40:41]
            real = torch.as_tensor(truth["frame"][left : left + n, j, 0], device="cuda")
            rp, rv = w.m.perception.periphery(real[:, None])
            for name, value in zip(("tok", "cls", "conf"), align(w, rp, rv, st.p, st.v)):
                put("reader_" + name, value)
            put("reader_kind", w.reader(rp[:, 0].float(), rv[:, 0].float()).argmax(-1).byte())
            lp = w.motion(st.p[:, 0].float(), st.v[:, 0].float(), a[:, 0])[0]
            put("prior", lp.exp())
            put("atoms", w.motion.protos.long().expand(n, -1, -1))
            for draw in range(2):
                key = old.seedof("branch", left, draw, 0)
                step = w.sampled_step(st, a, key + 1000)
                if draw == 0:
                    for variant, br, cmd in [
                        ("blind", st, a),
                        ("direct", branches[0], a),
                        ("belief", st, action[:, 0, :1]),
                    ]:
                        row, x = trace(w, tap, reader, br, cmd, fix, key, variant == "blind")
                        for k, v in row.items():
                            put(variant + "_" + k, v)
                    state = st.fork()
                    p, z, _, _, _ = w.generate(state, c, 40, torch.zeros_like(step), key, advance=False)
                    for k, v in zip(
                        ("tok", "cls", "conf"),
                        live.measured(
                            st.p[:, 0].float(), p, w.reader(st.p[:, 0].float(), st.v[:, 0].float()), z
                        ),
                    ):
                        put("held_" + k, v)
                    # Conditioned probe, but first pre-injection must be identical to address-blind.
                    state = st.fork()
                    with T.autocast(w.device, w.cfg):
                        state.bank.read(st.xy + step, c["ts"][:, 40:41], c["episode"][:, 40:41], fix)
                    row, x = trace(w, tap, reader, st, a, fix, key, True, state.bank)
                    assert torch.equal(
                        row["prob"][:, 0],
                        entries["blind_prob"][-1][:, 0]
                        if torch.is_tensor(entries["blind_prob"][-1])
                        else torch.as_tensor(entries["blind_prob"][-1][:, 0], device=w.device),
                    )
                    for k, v in row.items():
                        put("read_" + k, v)
                for method, world in [("native", w), ("correction", cor)]:
                    state = st.fork()
                    fields = {}

                    def add(k, v):
                        if torch.is_tensor(v):
                            v = v.cpu().numpy()
                        fields.setdefault(k, []).append(v)

                    for h in range(4):
                        cmd = action[:, j, h : h + 1]
                        s = old.seedof("branch", left, draw, h)
                        d = world.sampled_step(state, cmd, s + 1000)
                        add("mean", reward(world, state.belief))
                        add("move", d[:, 0])
                        pp = state.p[:, 0].float()
                        ref = world.reader(pp, state.v[:, 0].float())
                        p, z, rgb, signals, nll = world.generate(state, c, 40 + h, d, s)
                        if h == 0 and draw == 0 and method == "native":
                            torch.testing.assert_close(p, x[:, 0], rtol=0, atol=0)
                        for k, v in zip(("tok", "cls", "conf"), live.measured(pp, p, ref, z)):
                            add(k, v)
                        add("nll", nll)
                        add("rew", signals[1][:, 0])
                        add("end", signals[2][:, 0])
                        add("kind", z.argmax(-1).byte())
                        target = torch.as_tensor(truth["frame"][left : left + n, j, h], device=w.device)
                        actual_rgb = (
                            target.reshape(n, 9, 7, 9, 7, 3)
                            .transpose(2, 3)
                            .reshape(n, 81, 147)[:, :63]
                            .float()
                            / 127.5
                            - 1
                        )
                        add("mse", (rgb - actual_rgb).square().mean((1, 2)))
                    for k, v in fields.items():
                        put(method + "_" + k, np.stack(v, 1))
        batch = {}
        for k, r in entries.items():
            v = np.stack(r, 1)
            if len(r) == 12:
                v = v.reshape(n, 6, 2, *v.shape[2:])
            assert v.shape[:2] == (n, 6)
            batch[k] = v
        save(part, **batch)
        allparts.append(batch)
        print(
            seed,
            left + n,
            "of",
            stop,
            "elapsed",
            round(time.monotonic() - tick),
            "peak",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )
    if stop == len(cases):
        save(dest, **combine(allparts))


if __name__ == "__main__":
    main(int(sys.argv[1]), *map(int, sys.argv[2:]))
