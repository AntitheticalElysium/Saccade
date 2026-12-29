"""Compare every question adjoint with the trained module, before the lookup kernels."""

import sys, json
from base import DIR, BASE, WORLD, torch, M
import check_local as t
import form
from gpu_checks import interval


def test(layer, device, n):
    torch.manual_seed(2692)
    x = torch.randn(n, 256, device=device, requires_grad=True)
    layer.emulate = device == "cpu"
    params = [x, layer.lie, *layer.question.parameters()]
    grad = [torch.randn_like(v) for v in layer.ask(x)]

    def call(fn):
        out = fn(layer, x)
        return [v.detach() for v in out], torch.autograd.grad(out, params, grad)

    base = call(form.original)
    new = call(form.ask)
    validation = {}
    for j, name in enumerate(["output", "grad"]):
        validation[name] = [t.rel(a, b) for a, b in zip(base[j], new[j])]
        print(n, name, [round(x["rel"], 8) for x in validation[name]])
        assert max(q["rel"] for q in validation[name]) < 5.0e-5
    if device == "cuda":
        validation["base"] = interval(lambda: call(form.original), m=4, n=20)
        validation["new"] = interval(lambda: call(form.ask), m=4, n=20)
        print(validation["base"], validation["new"])
    return validation


if __name__ == "__main__":
    device = sys.argv[1]
    ck = torch.load(BASE / "ckpt_02.pt", map_location="cpu", weights_only=False, mmap=True)
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    layer = m.denoiser.place.to(device)
    out = {}
    for k in (False, True):
        layer.fields.on[-3:] = k
        out[str(k)] = test(layer, device, 47 if device == "cpu" else 43821)
    (DIR / f"form_{WORLD}_{device}.json").write_text(json.dumps(out, indent=1) + "\n")
