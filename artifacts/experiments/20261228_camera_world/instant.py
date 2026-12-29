"""Stepping the same three location reads with last-step carry.
Each pass has to advance from its OWN previous estimate in the present
64-step window. Earlier rounds define a new linearization and are not
three independent measurements of the same scene.
"""

from pathlib import Path
import torch
import json
from unittest.mock import patch
import sys

import replay
import place_ref
import walk3
from before import prior
from local import Camera
from runtime import variants, check, TR


def single(module, x0, P0, step, at, proof, more, first, fast, internal=None):
    assert not torch.is_grad_enabled() and len(step[0]) == 1
    b, L = proof
    a, t = module.noise(step)
    q = torch.stack((a, a, t), -1) + torch.cat([more[..., :1], more], -1)
    old = module.anchor
    A, travel = walk3.coefficients(step, old)
    shift = old + travel - at + (A @ (x0[:, None] - old)[..., None])[..., 0]
    A = A.masked_fill(first[..., None, None], 0.0)
    shift = shift.masked_fill(first[..., None], 0.0)
    q = torch.where(first[..., None], module.origin_variance, q)
    offset, P, m, v = walk3.Filter.apply(A, shift, q, b, L, P0)
    if internal is not None:
        internal.extend((at + m, v))
    return at + offset, P


STEP = variants.replacement(Camera.update, [(" = filtered(", " = single(")], single=single)


def stream(net, x, P, signals, u, initial, visible, past):
    previous = x[:, 0:1]
    position, spread = prior(net, previous, P[:, 0:1], u, initial)
    state = position, spread
    locations, variance, outputs = [position], [spread], []
    for k in range(3):
        net.anchor = x[:, k : k + 1]
        out, state, marks = STEP(
            net, k, signals[:, k : k + 1], x[:, k + 1], P[:, k + 1], u, initial, state, visible, past, True
        )
        locations.append(state[0])
        variance.append(state[1])
        outputs.append(out)
    return torch.cat(locations, 1), torch.cat(variance, 1), torch.cat(outputs, 1)


def batched(model, x0, P0, signals, u, first, visible, past):
    state = model.zero_proof(x0, P0, u, first, True)
    locations, variance, outputs = [state[0]], [state[1]], []
    for k in range(3):
        out, state, _ = model.update(k, signals[:, :, k], x0, P0, u, first, state, visible, past, True)
        locations.append(state[0])
        variance.append(state[1])
        outputs.append(out)
    return torch.stack(locations, 2), torch.stack(variance, 2), torch.stack(outputs, 2)


def fixed(n, dev):
    reference, z = place_ref.fixture(dev, n)
    weight = reference.state_dict()
    model = Camera().to(dev).eval()
    model.load_state_dict({k: weight.get(k, v) for k, v in model.state_dict().items()})
    offset = z["x0"][:, None, :]
    a = z["look"].shape[1]
    u = z["u"]
    fresh = torch.zeros(n, a, dtype=torch.bool, device=dev)
    visible = z["rel"], reference.code(z["look"]), z["on"]
    past = z["m"], reference.code(z["mlook"]), z["a"], z["ok"], z["bulk"]
    x0 = offset[:, 0]
    p0 = z["P0"]
    signals = torch.randn(n, a, 3, 256, device=dev)
    return model, (x0, p0, signals, u, fresh, visible, past)


def single_data(seq):
    x0, p0, signals, u, first, seen, past = seq
    x = x0[:, None].expand(-1, 4, -1).contiguous()
    p = p0[:, None].expand(-1, 4, -1, -1).contiguous()
    return x, p, signals, u, first, seen, past


def forward(net, stream_data, activation):
    x, p, f, u, start, seen, past = single_data(stream_data)
    ts = f.shape[1]

    def data(t):
        return (x, p, f[:, t], u[:, t : t + 1], start[:, t : t + 1], *(a[:, t : t + 1] for a in seen))

    args = tuple(v.contiguous().clone() for v in data(0))

    # The memory bank is shared by all of the observations until publication.
    def step():
        return stream(net, *args[:5], args[5:], past)

    fresh = torch.cuda.Stream()
    fresh.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(fresh):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(fresh)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = step()

    def execute(save):
        found = []
        for i in range(ts):
            inp = data(i)
            if i:
                inp = (*result[:2], *inp[2:])
            torch._foreach_copy_(args, inp)
            graph.replay()
            if save:
                found.append(tuple(a.clone() for a in result))
        if save:
            return tuple(torch.stack(v, 1) for v in zip(*found))

    answers = execute(True)
    cost = place_ref.timed(lambda: execute(False), 7)
    return answers, cost


def diff(x, y):
    err = x - y
    return [float(err.norm() / y.norm().clamp(min=1.0e-7)), float(err.abs().max())]


@torch.no_grad()
def tests(name, optimized=False):
    check()
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.85)
    details = []
    # No private early stopping, no pilot behaviour claim. Use a changing
    # sequence of representative hidden inputs at every layer.
    torch.manual_seed(1210)
    net, data = fixed(16, "cuda")
    for kind in ("straight", "boundary"):
        original = list(data)
        if kind == "boundary":
            m = torch.arange(64, device="cuda")[None] == (torch.arange(16, device="cuda") * 3 + 5)[:, None]
            original[4] = m
            original[3] = original[3].masked_fill(m[..., None], 0.0)
            original[5] = (*original[5][:2], original[5][2] & (m.cumsum(1) == 0)[..., None])
        with place_ref.choice("fast"):
            before = batched(net, *original)
            for split in [16] if optimized else [4, 16]:
                with patch.object(Camera, "compare", replay.contiguous_slices(split)):
                    reference = batched(net, *original)
                    if optimized:
                        import quick_live

                        with patch.dict(globals(), {"stream": quick_live.stream}):
                            result, price = forward(net, original, None)
                    else:
                        result, price = forward(net, original, None)
                note = dict(
                    case=kind,
                    streams=split,
                    clock=price,
                    causal=[diff(x, y) for x, y in zip(result, reference)],
                    parallel=[diff(x, y) for x, y in zip(reference, before)],
                )
                print(kind, split, price["median"], note["causal"], note["parallel"], flush=True)
                details.append(note)
                (Path(__file__).parent / (name + ".json")).write_text(
                    json.dumps(details, allow_nan=False, indent=1) + "\n"
                )


if __name__ == "__main__":
    tests(sys.argv[1], len(sys.argv) > 2)
