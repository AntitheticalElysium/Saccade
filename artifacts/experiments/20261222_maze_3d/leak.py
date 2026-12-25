"""What each way of taking gradients leaves in memory (RESULTS.md, The run to the end). The checkpoint's diagnostic
(train.py, encoder_grad_norms) keeps its graph and never frees it: the memory's run holds its reads, the reads their graph,
and the graph, through the layers' replay functions, the run. On the CPU, the read kernel replaced by one of the same shape.
Run: PYTHONPATH=<this folder> ARM_DEVICE=cpu TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES= MALLOC_MMAP_THRESHOLD_=65536 python -P leak.py"""
import ctypes, gc, os, sys

import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import test_arm as TA
from saccade import fused as FU, model as M, train as TR


class Plain(torch.autograd.Function):
    """The kernel's shapes and what it saves, without its arithmetic."""
    @staticmethod
    def forward(ctx, q, z, empty, key, val, src, where, spans, pair, *rest):
        out, seen = q.float() * .5, torch.ones(*q.shape[:2], 1 << pair.shape[1].bit_length())
        ctx.save_for_backward(q, z, empty, key, val, src, where, spans, pair, out, seen)
        ctx.like = z.shape, empty.shape, [(f.shape, f.dtype) for f in rest[5:]]
        return out, seen

    @staticmethod
    def backward(ctx, grad, turn):
        z, empty, fresh = ctx.like
        return (grad.to(ctx.saved_tensors[0].dtype) * .5, torch.zeros(z), torch.zeros(empty), *([None] * 11),
                *(torch.zeros(s, dtype=d) for s, d in fresh))


FU.Sightings.apply = Plain.apply
torch.set_num_threads(2)
TA.T = T = 6
m = M.M0(TR.load_cfg()).train()
m.denoiser.checkpoint = True
data, weights = TA.stream(2), [p for p in m.parameters() if p.requires_grad]


def loss():
    c, x, memory, noise = data
    x = tuple(z.clone().requires_grad_() for z in x)                     # stand for the encoder's percepts
    store = m.denoiser.place.store(TA.B, 60, "cpu", blank=TA.P)
    for a in (0, T):
        sl, new = slice(a, a + TA.P + T), slice(a + TA.P, a + TA.P + T)
        cc = {k: v[:, sl] for k, v in c.items()}
        run = m.denoiser.place.run(store, M.Percept(*(z[:, new] for z in x), c["fixation"][:, new]), cc, TA.P)
        zc = tuple(7 / 8 * z[:, sl] + 1 / 8 * n[:, sl] for z, n in zip(x, noise))
        code = torch.full(cc["valid"].shape, M.shortcut_code(7, 3, 8))
        with torch.set_grad_enabled(a > 0):
            o = m.denoiser(zc, (code, code), cc["prev_action"], tuple(q[:, sl] for q in memory), cc["fixation"], cc["episode"],
                           cc["valid"], cc["position"], run)
        store.t += T
    return sum(q.float().square().mean() for q in o), x


def update(l, x):
    l.backward(), m.zero_grad(set_to_none=True)


def diagnostic(l, x):
    torch.autograd.grad(l, x, retain_graph=True, allow_unused=True)


def diagnostic_freed(l, x):
    diagnostic(l, x), torch.autograd.grad(l, weights, allow_unused=True)   # the whole graph once more, not kept


def held():
    gc.collect(), ctypes.CDLL("libc.so.6").malloc_trim(0)
    return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2 ** 20


for _ in range(3):
    update(*loss())
for way in (update, diagnostic_freed, diagnostic):
    a = [held()]
    for _ in range(4):
        way(*loss()), a.append(held())
    print(f"{way.__name__:17s} MiB still held after 1 to 4 calls: {[round(b - a[0]) for b in a[1:]]}", flush=True)
