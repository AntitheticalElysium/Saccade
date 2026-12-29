"""Causal frozen replay. Score preparations are independent of a target's appearance and incoming outcome.
The small decoder at the terminal question is the original denoiser. No location probe is fitted here.
"""

from collections import defaultdict
import gc, json, math, sys, time
from contextlib import ExitStack, nullcontext, contextmanager
from base29 import M, SP, TR, GPU, torch, np, HERE, CK, SHA, RUN, world, record, sha, save
from core29 import Arm, Route, section, block, zeros, settle, P, DEV
import spatial29 as R
import belief29 as B
from torch.nn import functional as F
from pathlib import Path

PANEL = Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"


@contextmanager
def collect(den):
    # Commit only the real prefix. Do not recompute temporal attention under a query intervention.
    slices = []

    def watch(mod, args, out):
        slices.append(out[1])

    try:
        handles = [b.register_forward_hook(watch) for b in den.blocks if b.temporal]
        yield slices
    finally:
        for h in handles:
            h.remove()


def take(model, slot, place, state, memory, old, run, code, noise):
    tok = tuple(
        (a * (1.0 - code / model.denoiser.k_max) + x.float() * (code / model.denoiser.k_max)).to(x.dtype)
        for x, a in zip(state, noise)
    )
    c = slot
    z = torch.full_like(
        c["world"], M.shortcut_code(code, model.denoiser.k_max.bit_length() - 1, model.denoiser.k_max)
    )
    with collect(model.denoiser) as slices:
        model.denoiser(
            tok, z, c["prev_action"], memory, c["fixation"], c["episode"], c["valid"], c["position"], run
        )
    return slices


class Ledger:
    def __init__(self, agent, b, n, at, device):
        self.agent = agent
        self.device = device
        self.n = n
        self.b = b
        self.bank = None
        self.sequence = at
        # Each question needs the four preceding real frames. Precompute which frames to retain.
        w = self.agent.denoiser.window
        assert at.min() >= w and at.max() < n
        self.needed = at[:, :, None] - torch.arange(w, 0, -1)[None, None]
        self.saved = torch.zeros_like(self.needed)
        self.tape = self.needed.to(device)

    def add(self, slices, a, end):
        if self.bank is None:
            self.bank = [
                tuple(z.new_zeros(self.b, *self.needed.shape[1:], *z.shape[2:]) for z in tup)
                for tup in slices
            ]
        x = torch.where((self.needed >= a) & (self.needed < end))
        self.saved[x] += 1
        b, j, k = [u.to(self.device) for u in x]
        t = self.tape[b, j, k] - a + P
        for row, parts in zip(self.bank, slices, strict=True):
            for arr, z in zip(row, parts, strict=True):
                arr[b, j, k] = z[b, t]

    def cache(self, index):
        assert torch.all(self.saved == 1)
        return dict(
            t=self.agent.denoiser.window,
            kv=[tuple(z.flatten(0, 1)[index] for z in table) for table in self.bank],
        )


def make_visible(
    model, c, record, cache, mind, carry, spatial, data, arm, mem, a, l, mode, gen, interventions
):
    end = a + l
    q = section(data[1], a, end)
    st = Route(model, mind, arm, spatial, q, mode)
    with st.use(), TR.autocast(cache.device, model.cfg):
        settle(model, c, mem, cache)
        percept = model.perception(c["frames"], c["fixation"])
        before, after = model.record.scan(percept.p, c["first"], record)
        new_record = after[:, l - 1].clone()
        z = M.Percept(*(q_[:, P:] for q_ in percept.parts()), percept.fix[:, P:])
        embed = model.belief.percept_embed(z, after[:, P:].to(z.p.dtype))
        tok = model.belief.tokens(embed, *(c[n][:, P:] for n in ["reward", "terminated", "action", "felt"]))
        past = model.belief.recollection.past(mem)
        first = c["first"][:, P:]
        seq = first.long().cumsum(1).repeat_interleave(2, 1)
        from recurrence29 import versions

        extra = versions(model, tok, carry, past, seq, first, interventions)
        hid, recur = model.belief(tok, (*carry[:-1], past), seq, fresh=first)
        post, pred = hid[:, ::2], hid[:, 1::2]
        estimated = torch.cat([cache.to(pred.dtype), pred[:, :-1]], 1) * (~c["first"])[..., None]
        pre = estimated[:, P:]
        cache = torch.cat([estimated[:, -P:], pred[:, -1:]], 1).detach().float()
        r = c["reward"][:, P:]
        paid = model.outcome.surprise(pre, r, c["terminated"][:, P:])
        proprio = model.outcome.features(pre, None)
        reward = model.outcome.reward_logp(proprio, r)
        read = model.denoiser.place.run(mem, z, c, P, post, paid)
        memory = (model.belief.memory(estimated), before.to(z.p.dtype))
        code = model.cfg["shortcut"]["context_signal"]
        noise = tuple(torch.randn(t.shape, device=t.device, generator=gen) for t in percept.parts())
        slices = take(model, c, mem, percept.parts(), memory, mem, read, code, noise)
        mem.t += l
        next_ = (mem, (*recur[:-1], carry[-1]), cache, new_record, st.update.after())
        # Information available at each moment, before the arriving view
        props = dict(
            see=z.p,
            fix=z.fix,
            prior=pre,
            record=before[:, P:],
            posterior=post,
            field=st.update.prior(),
            estimate=st.update.h[:, P + 1 :],
            noise=st.update.risk,
            forecast=reward,
            **extra,
        )
    return next_, props, slices


@torch.no_grad()
def replay(model, head, arm, data, times, mode="full", seed=1471, width=64, interventions=()):
    b, total = data[1]["pose"].shape[:2]
    device = data[0]["position"].device
    logs = defaultdict(list)
    book = Ledger(model, b, total, times, device)
    gen = torch.Generator(device=device).manual_seed(seed)
    ctx = zeros(b, total, model, device)
    for a in range(0, total, width):
        mem, carry, cache, recorded, spatial = ctx
        l = min(width, total - a)
        c = section(data[0], a, a + l + P)
        ctx, values, present = make_visible(
            model, c, recorded, cache, head, carry, spatial, data, arm, mem, a, l, mode, gen, interventions
        )
        book.add(present, a, a + l)
        for k, v in values.items():
            logs[k].append(v)
    assert mem.t == total + P
    assert torch.equal(mem.point[:, P:, :], SP.point(data[0]["position"][:, P:])[:, :, mem.slots])
    assert torch.equal(mem.eye[:, P:], SP.eye(data[0]["position"][:, P:]))
    hist = {k: torch.cat(rows, 1) for k, rows in logs.items()}
    hist["prefix"] = hist["noise"].cumsum(1)
    return book, mem, hist


def recovered(head, arm, data, history, mode):
    xa = data[1]
    b, l = xa["pose"].shape[:2]
    piece = B.initial(b, history["posterior"].device, P)
    fields = []
    amounts = []
    for i in range(0, l, 64):
        s = section(xa, i, i + 64)
        h = history.get("post_" + mode, history["posterior"])[:, i : i + 64]
        sense = head.encode(s, i)
        if mode == "other":
            assert b > 1
            h = h.roll(1, 0)
        if mode == "mismatch":
            assert b > 1
            sense = (sense[0].roll(1, 0), *sense[1:])
        elif mode == "empty":
            sense = (sense[0], sense[1], torch.zeros_like(sense[2]), sense[3])
        y = head.predict(piece, s, sense, h, deny=mode == "deny")
        fields.append(y.prior())
        amounts.append(y.risk)
        piece = y.after()
    return torch.cat(fields, 1), torch.cat(amounts, 1).cumsum(1)


def shifts(h, trace, lane, t):
    count = trace.shape[1]
    k = B.clock(torch.arange(count, device=t.device))
    delta = h[lane, t] @ k.T
    delta = delta - delta.gather(2, t[:, None, None].expand(-1, 2, 1))
    var = trace[lane, t - 1, None] - trace[lane]
    return F.pad(delta.transpose(-1, -2), (0, 0, P, 0)).contiguous(), F.pad(
        var.clamp_min(0) + 1e-4, (P, 0), value=1.0
    ).contiguous()


@torch.no_grad()
def predict(model, arm, data, life, forecasts, repeat=2, seed=1946, chunk=32, safety=False, reveal=False):
    """A single historical context, multiple temporary questions. No current target signal."""
    book, mem, hist = life
    den = model.denoiser
    dev = book.device
    at = book.sequence.to(dev)
    b, n = at.shape
    idx = torch.arange(b * n, device=dev).repeat_interleave(repeat)
    lanes = idx // n
    stamps = at.flatten()[idx]
    gen = torch.Generator(device=dev).manual_seed(seed)
    noise = tuple(
        torch.randn((len(idx), 1, *u), device=dev, generator=gen)
        for u in ((81, den.inp[0].in_features), (9, den.inp[1].in_features), (den.inp[2].in_features,))
    )
    answers = defaultdict(list)
    if GPU:
        import fast29 as backend
    else:
        backend = R
    for step in range(0, len(idx), chunk):
        seg = slice(step, step + chunk)
        lane, t = lanes[seg], stamps[seg]
        codes = den.k_max.bit_length() - 1
        file = t + P
        levels = torch.full_like(file[:, None], M.shortcut_code(0, codes, den.k_max))
        pos = data[0]["position"][lane, file].clone()
        pos[:, 12:336] = 4.0 if safety else 0.0
        choice = torch.full((len(t), 1, 2), 7 if safety else 1, device=dev, dtype=torch.long)
        cache = book.cache(idx[seg])
        u = hist["prior"][lane, t][:, None]
        old = hist["record"][lane, t][:, None]
        cmd = data[0]["prev_action"][lane, file][:, None]
        current = tuple(v[seg] for v in noise)
        if safety:
            current = (current[0], current[1] * 3.7, current[2])
        with TR.autocast(dev, model.cfg):
            told = model.belief.memory(u), old.to(u.dtype)
            for name, (h, trace) in forecasts.items():
                with torch.autocast(dev.type, enabled=False):
                    if name == "earlier":
                        d = F.pad(h.flatten(0, 1)[idx[seg]], (0, 0, P, 0)).contiguous()
                        v = F.pad(
                            0.001 * (trace[lane, t - 1, None] - trace[lane]).float().clamp_min(0) + 1e-4,
                            (P, 0),
                            value=1.0,
                        ).contiguous()
                    else:
                        d, v = shifts(h, trace, lane, t)
                    if name in ("off", "weight", "file"):
                        d.zero_()
                    if name in ("file", "off", "move"):
                        v = None
                    border = arm.border if name not in ("file", "off", "earlier") else 0.0
                    w = data[0]["world"][lane, file][:, None]
                    episode = data[0]["episode"][lane, file][:, None]
                    if name == "off":
                        w = torch.full_like(w, -1)
                    dispatch = backend.Dispatch(d, v, border)
                with dispatch.use(backend.read):
                    reads = M.PlaceRun(
                        den.place, mem, lane[:, None], file[:, None], pos[:, None], w, episode, mem.t
                    )
                    pred = den.step(current, levels, cmd, told, choice, cache, pos[:, None], place=reads)[0][
                        0
                    ][:, 0].float()
                    err = (pred - hist["see"][lane, t].float()).square().mean(-1)
                    answers[name].append(pred if reveal else err)
    return {k: torch.cat(v).unflatten(0, (b, n, repeat)).mean(2) for k, v in answers.items()}


def answers(head, arm, data, life, modes):
    h = life[2]
    result = {}
    for name in modes:
        if name in ("full", "off", "weight", "file", "move"):
            result[name] = h["field"], h["prefix"]
        else:
            result[name] = recovered(head, arm, data, h, name)
    return result
