"""Private graphs for a single camera update. They remember no experiences.
The forward and reverse graph replay the same operations on a copied input.
Outputs and all derivatives are copied out before reusing temporary memory.
"""

import contextlib
import copy
import torch
from unittest.mock import patch
from local import C, Camera
from combined import pinned

PIECE = Camera.update


def contiguous_slices(size=4):
    src = pinned.decode()
    line = "for g in torch.arange(len(x)).split(4):"
    assert src.count(line) == 1
    # CUDA graph capture does not allow allocating an index tensor on the CPU.
    src = src.replace(line, "for a0 in range(0,len(x),4):\n            g=slice(a0,a0+4)")
    src = src.replace("range(0,len(x),4)", "range(0,len(x)," + str(size) + ")").replace(
        "slice(a0,a0+4)", "slice(a0,a0+" + str(size) + ")"
    )
    scope = dict(C.__dict__)
    exec(compile(src, "<contiguous sensor>", "exec"), scope)

    def point(f, *v, **kw):
        return f(*v)

    scope["checkpoint"] = point
    return scope["Where"].compare


def alias(source):
    # Do not share autograd leaves with a graph built on a different stream.
    # Share parameter storage, so every replay sees the current weights.
    out = copy.copy(source)
    out._parameters = {
        k: torch.nn.Parameter(p.detach(), requires_grad=p.requires_grad) if p is not None else None
        for k, p in source._parameters.items()
    }
    out._modules = {k: alias(m) if m is not None else None for k, m in source._modules.items()}
    return out


class Graph:
    def __init__(self, net, k, args, pool, train):
        self.net = net
        self.k = k
        self.values = tuple(
            a.detach().contiguous().clone().requires_grad_(train and a.requires_grad) for a in args
        )
        self.width = len(self.values)
        self.variables = tuple(t for name, t in net.named_parameters() if not name.startswith("dnn."))
        net = alias(net)
        independent = tuple(t for name, t in net.named_parameters() if not name.startswith("dnn."))
        assert all(x.data_ptr() == y.data_ptr() for x, y in zip(independent, self.variables, strict=True))
        self.condition = tuple(t for t in self.values + independent if t.requires_grad)

        def compute():
            y, mu, cov, step, fresh, x, v, *tail = self.values
            out, current, note = PIECE(
                net, k, y, mu, cov, step, fresh, (x, v), tuple(tail[:3]), tuple(tail[3:]), True
            )
            return (out, *current, *note, *net.linearization)

        def adjoint():
            active = compute()[:7]
            return torch.autograd.grad(active, self.condition, self.grad, allow_unused=True)

        new = torch.cuda.Stream()
        new.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(new), torch.autocast("cuda", enabled=False):
            with torch.no_grad():
                proto = compute()
            if train:
                self.grad = tuple(torch.zeros_like(z) for z in proto[:7])
                with torch.enable_grad():
                    adjoint()
            del proto
        torch.cuda.current_stream().wait_stream(new)
        self.forward = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(self.forward, pool=pool, stream=new),
            torch.no_grad(),
            torch.autocast("cuda", enabled=False),
        ):
            self.output = compute()
        if train:
            self.backward = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(self.backward, pool=pool, stream=new),
                torch.enable_grad(),
                torch.autocast("cuda", enabled=False),
            ):
                self.dx = adjoint()
        self.net.linearization = []

    def load(self, x):
        torch._foreach_copy_(list(self.values), list(x))


class One(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scope, *x):
        ctx.scope = scope
        ctx.save_for_backward(*x)
        scope.load(x[: scope.width])
        scope.forward.replay()
        out = tuple(z.clone() for z in scope.output)
        ctx.mark_non_differentiable(*out[-2:])
        return out

    @staticmethod
    def backward(ctx, *grad):
        g = ctx.scope
        inputs = ctx.saved_tensors
        g.load(inputs[: g.width])
        torch._foreach_copy_(list(g.grad), list(grad[:7]))
        g.backward.replay()
        use = iter(g.dx)

        def original(t):
            if not t.requires_grad:
                return None
            value = next(use)
            return None if value is None else value.clone()

        return (None, *(original(t) for t in inputs))


def share(original, verify=False):
    def paired(self, r, x, P, visible, past):
        n = len(x) // 2
        assert n * 2 == len(x)
        if verify and not torch.cuda.is_current_stream_capturing():
            assert all(torch.equal(v[:n], v[n:]) for v in (x, P, *visible, *past))
        out = original(self, r, x[:n], P[:n], tuple(v[:n] for v in visible), tuple(v[:n] for v in past))
        return tuple(torch.cat([v, v]) for v in out)

    return paired


@contextlib.contextmanager
def use(cache=None, shared=False):
    cache = {} if cache is None else cache

    def replay(self, k, p, x0, P0, u, first, state, visible, past, fast):
        args = p, x0, P0, u, first, state[0].detach(), state[1].detach(), *visible, *past
        train = torch.is_grad_enabled()
        label = (id(self), k, train, tuple((tuple(a.shape), a.dtype, a.requires_grad) for a in args))
        if label not in cache:
            cache[label] = Graph(self, k, args, None, train)
        graph = cache[label]
        out = One.apply(graph, *args, *graph.variables)
        self.linearization = list(out[7:])
        return out[0], tuple(out[1:3]), tuple(out[3:7])

    orig = contiguous_slices()
    if shared:
        orig = share(orig)
    with patch.object(Camera, "compare", orig), patch.object(Camera, "update", replay):
        yield cache
