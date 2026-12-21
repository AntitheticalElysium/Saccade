"""The exact age-free belief read. Accumulate only after the causal lag. Preserve reset and endpoint semantics."""

from common import *
from saccade import gaze_credit as GC, predictive_eye as PE


def blank(b, d):
    return (
        torch.zeros(b, 8, 256, device=d),
        torch.zeros(b, 5, 8, 256, device=d),
        torch.zeros(b, 8, device=d),
    )


def step(z, k, v, first):
    base, pending, prev = z
    active = torch.where(first[:, None, None], pending.sum(1), pending[:, 0])
    base = base + active
    write = prev[:, :, None] * v[:, None, :]
    queue = torch.cat([pending[:, 1:], write[:, None]], 1).masked_fill(first[:, None, None, None], 0.0)
    return (base, queue, k)


def scan(z, k, v, first):
    # Each read uses the actual preceding action at the same depth. The first observation of a
    # new life cannot be an outcome of the last body's command, and flushes every pending row.
    base, pending, prev = z
    b, t, _ = k.shape
    key = torch.cat([prev[:, None, :], k[:, :-1]], 1)
    u = (key[:, :, :, None] * v[:, :, None, :]).masked_fill(first[:, :, None, None], 0.0)
    seq = torch.cat([pending, u], 1)
    j = torch.arange(t, device=k.device)[None]
    last = torch.where(first, j + 5, 0).cummax(1).values
    valid = torch.maximum(1 + j, last)
    total = F.pad(seq.cumsum(1), (0, 0, 0, 0, 1, 0))
    a = total[torch.arange(b, device=k.device)[:, None], valid] + base[:, None]
    # All eligible observations have been consumed. Do not re-add rows that a death already flushed.
    tail = seq[:, -5:].masked_fill(
        (torch.arange(t, t + 5, device=k.device)[None, :] < valid[:, -1:])[:, :, None, None], 0.0
    )
    return a, (a[:, -1].detach().clone(), tail.detach().clone(), k[:, -1].detach().clone())


def read(h, p, s):
    x = h.n(p)
    q = h.query(x).softmax(-1)
    value = (s * q[:, :, :, None]).sum(2)
    value = value / value.sum(2, keepdim=True).clamp_min(1.0e-10)
    return h.read(torch.cat([x, 16 * ((value + 1.0e-9).sqrt() - math.sqrt(1.0e-9))], 2))


def belief(b, x, carry, seq_idx=None, backend=None):
    # Three executions of the same mathematical read. Anticipatory eye, learner and hypothetical crop.
    mode = b.mode
    ctl = b.ctl
    h = ctl.model.assoc
    new = []
    for i, (norm, mix, c) in enumerate(zip(b.norms, b.mixers, carry)):
        if i == 3:
            with torch.autocast("cuda", enabled=False):
                p, a = x[:, ::2].float(), x[:, 1::2].float()
                if mode == "credit":
                    table = ctl.hypothesis.repeat_interleave(len(x) // len(ctl.hypothesis), 0)[:, None]
                else:
                    k, v = h.write(p, a)
                    if mode == "roll":
                        first = ctl.ctrl.rollout.buffers[5]
                        now = step(ctl.live, k[:, 0], v[:, 0], first)
                        torch._foreach_copy_(list(ctl.live), list(now))
                        table = now[0][:, None]
                    else:
                        part = ctl.part
                        table, u = scan(part.old, k, v, part.c["first"][:, P:])
                        if not part.appended:
                            part.new = u
                            part.fields.update(key=k, value=v, percept=p, after_command=a)
                            part.db.append(part.fields)
                            part.appended = True
                delta = read(h, p, table)
                x = torch.stack([p + delta, a], 2).flatten(1, 2).to(x.dtype)
        y, c = mix(norm(x), c, seq_idx, backend)
        x = x + y
        new.append(c)
    return b.final_norm(x), tuple(new)


def attach_eye(ctx):
    controller = ctx.ctrl
    native = controller.rollout.step

    def record(args, carry, base):
        # The native graph builder warms up by running three times. Do not advance scratch history.
        if controller.rollout.graph is None:
            save = [u.clone() for u in ctx.live]
            native(args, carry, base)
            torch._foreach_copy_(list(ctx.live), save)
        return native(args, carry, base)

    controller.rollout.step = record
    origin = GC.Credit.before

    def before(self, t, carry, pred):
        result = origin(self, t, carry, pred)
        if result is not None:
            rows = result[-1]
            base, pending, _ = ctx.live
            valid = base[rows] + pending[rows, 0]
            # select_sites requires eight valid previous observations in this life
            for j, r in enumerate(self.by_step[t]):
                ctx.snapshots[(t, int(r))] = valid[j]
        return result

    GC.Credit.before = before

    # The Phase 5 spatial path injects at coarse cells only. Do not accidentally add active
    # fine-token injections when the eye teacher re-lays a view for alternative windows.
    def take(mem, reads, row, times, repeat, fix):
        if reads is None:
            return None
        return M.PlaceReads(mem, {s: repeat(v[row, times, None]) for s, v in reads.items()})

    GC.take_reads = take


def check():
    torch.manual_seed(1213)
    h = Association()
    first = torch.zeros(3, 55, dtype=torch.bool)
    first[:, 0] = True
    first[0, [1, 6, 12, 22, 32]] = True
    first[1, [7, 13, 14, 15, 52]] = True
    p = torch.randn(3, 55, 256, requires_grad=True)
    a = torch.randn_like(p, requires_grad=True)
    k, v = h.write(p, a)
    ref = h(p, NS(rows=dict(key=k, value=v, first=first, life=first.cumsum(1)), t=55))
    slow, acc, parts = [], blank(3, "cpu"), []
    for i in range(len(first[0])):
        acc = step(acc, k[:, i], v[:, i], first[:, i])
        slow.append(acc[0])
    cache0 = blank(3, "cpu")
    for i, j in [(0, 4), (4, 12), (12, 19), (19, 32), (32, 55)]:
        ans, cache0 = scan(cache0, k[:, i:j], v[:, i:j], first[:, i:j])
        parts.append(ans)
    mixed = torch.cat(parts, 1)
    exact, _ = scan(blank(3, "cpu"), k, v, first)
    all_ = torch.stack(slow, 1)
    assert torch.allclose(all_, mixed, atol=2.0e-7, rtol=2.0e-6)
    y = read(h, p, exact)
    dy = torch.randn_like(y)
    norms = []
    for f in [ref, y]:
        norms.append(
            torch.cat(
                [
                    r.flatten()
                    for r in torch.autograd.grad(
                        f, [p, a, *[z for n, z in h.named_parameters() if n != "age"]], dy, retain_graph=True
                    )
                ]
            )
        )
    res = dict(
        rel_grad=float((norms[0] - norms[1]).norm() / norms[0].norm()),
        max_message=float((y - ref).abs().max().detach()),
        step_vs_chunk=float((all_ - mixed).abs().max().detach()),
    )
    assert res["rel_grad"] < 1.0e-5 and res["max_message"] < 2.0e-6, res
    print(res)
    save("table_parity", res)


if __name__ == "__main__":
    check()
