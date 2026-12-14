"""Batch identical frozen backbones for followers consuming a fixed movement, gaze and outcome tape."""

from contextlib import contextmanager

import torch

from saccade import model as M
from saccade import train as T


@contextmanager
def paired_gaussians(gen, lanes, repeats):
    # November's paired-noise construction. One draw per original lane.
    native = torch.randn

    def draw(shape, *args, **kwargs):
        if kwargs.get("generator") is gen and len(shape) > 0 and shape[0] == lanes * repeats:
            z = native((lanes, *shape[1:]), *args, **kwargs)
            return z.repeat((repeats,) + (1,) * (z.ndim - 1))
        return native(shape, *args, **kwargs)

    torch.randn = draw
    try:
        yield
    finally:
        torch.randn = native


class StackPlace(M.PlaceReads):
    def __init__(self, mem, banks, n):
        self.mem, self.banks, self.n = mem, banks, n
        self.capture = None
        self._collect()

    def _collect(self):
        self.reads = {s: torch.cat([b.reads[s] for b in self.banks]) for s in range(len(self.mem.stores))}

    def look(self, fix):
        for b, f in zip(self.banks, fix.split(self.n)):
            b.look(f)
        self._collect()

    def __call__(self, i, x):
        if self.capture is not None and i % self.mem.share == 0:
            self.capture[i // self.mem.share] = x[:, :, : M.NT]
        return super().__call__(i, x)

    def commit(self):
        for j, b in enumerate(self.banks):
            sl = slice(j * self.n, (j + 1) * self.n)
            b.capture = [v[sl] for v in self.capture]
            b.commit()
        self.capture = None


@contextmanager
def use_cues(den, worlds, n):
    # All parameterized native layers come from the same slow checkpoint.
    # Each already-prepared cue acts on its own fixed group of lanes.
    cond = den.cond
    hooks = []

    def by_arm(module, attribute):
        functions = []
        for w in worlds:
            target = w.den.out[0] if attribute == "out" else w.den.record_read
            functions.append(list(target._forward_hooks.values()) if w.den is not den else [])
        if not any(functions):
            return

        def apply(mod, inputs, output):
            ys = []
            for i, fs in enumerate(functions):
                sl = slice(i * n, (i + 1) * n)
                x = inputs[0][sl]
                y = output[sl]
                for fn in fs:
                    y = fn(mod, (x,), y)
                ys.append(y)
            return torch.cat(ys)

        hooks.append(module.register_forward_hook(apply))

    def mixed(code, action):
        y = cond(code, action)
        return torch.cat(
            [v + w.cue.signal(n).to(v.dtype) if w.kind == "global" else v for w, v in zip(worlds, y.split(n))]
        )

    if any(w.kind == "global" for w in worlds):
        den.cond = mixed
    try:
        by_arm(den.out[0], "out")
        by_arm(den.record_read, "record")
        yield
    finally:
        den.cond = cond
        for h in hooks:
            h.remove()


@torch.no_grad()
def followers(plain, worlds, states, c, t, step, seed, fixed):
    repeats = len(states)
    n = len(step)
    slice_t = slice(t, t + 1)
    dev = plain.device
    den = plain.den
    assert plain.kind == "none" and len({id(w) for w in worlds}) == len(worlds)
    pre = c["prev_action"][:, slice_t]
    fix, r, dead = fixed
    poses = []
    bs = []
    mem = []
    for w, st in zip(worlds, states):
        w.prepare(step, st.p, v=st.v, action=pre)
        xy = st.xy + step
        poses.append(xy)
        with T.autocast(dev, w.cfg):
            st.bank.read(xy, c["ts"][:, slice_t], c["episode"][:, slice_t], fix)
            mem.append(w.m.belief.memory(st.belief))
        bs.append(st.bank)
    assert all(st.cache["t"] == states[0].cache["t"] for st in states)
    cache = {
        "t": states[0].cache["t"],
        "kv": [
            (
                torch.cat([st.cache["kv"][layer][0] for st in states]),
                torch.cat([st.cache["kv"][layer][1] for st in states]),
            )
            for layer in range(len(states[0].cache["kv"]))
        ],
    }
    mem = torch.cat(mem), torch.cat([st.rec[:, None] for st in states])
    a = torch.cat([pre] * repeats)
    f = torch.cat([fix] * repeats)
    shared = StackPlace(den.place, bs, n)
    gen = torch.Generator(device=dev)
    with T.autocast(dev, plain.cfg), paired_gaussians(gen, n, repeats), use_cues(den, worlds, n):
        parts = M.sample(den, plain.shape, a, mem, f, cache, plain.cfg, gen.manual_seed(seed), place=shared)
        nxt = M.context_pass(den, parts, a, mem, f, cache, plain.cfg, gen.manual_seed(seed + 203), place=shared)
    out = []
    for j, (w, st, xy) in enumerate(zip(worlds, states, poses)):
        m = w.m
        sl = slice(j * n, (j + 1) * n)
        cur = [v[sl] for v in parts]
        st.cache = {"t": nxt["t"], "kv": [(k[sl], v[sl]) for k, v in nxt["kv"]]}
        with T.autocast(dev, w.cfg):
            cells = torch.arange(63, device=dev).expand(n, 1, -1)
            rgb = m.pixels(m.tsp.predict(st.belief, cur[0], cur[2], cells), cur[2], cells)[0]
            window = M.window(fix)
            w.last_fine = m.pixels(m.tsp.reconstruct(cur[1], cur[2], window), cur[2], window)[0][:, 0].float()
            h = m.outcome.features(st.belief, None)
            rnll = -m.outcome.reward_logp(h, c["reward"][:, slice_t]).float().reshape(-1)
            _, after = m.record.scan(m.record.input(cur[0]), c["first"][:, slice_t], st.rec)
            emb = m.belief.percept_embed(M.Percept(*cur, fix), after)
            y, st.carry = m.belief(
                m.belief.tokens(emb, r, dead, c["action"][:, slice_t]), st.carry, backend="contiguous"
            )
            st.belief = y[:, 1:2]
            st.rec = after[:, 0]
            st.xy = xy
            st.p, st.v = cur[0], cur[2]
        classes = w.reader(cur[0][:, 0].float(), cur[2][:, 0].float())
        out.append((cur[0][:, 0].float(), classes, rgb[:, 0].float(), fixed, rnll))
    return out
