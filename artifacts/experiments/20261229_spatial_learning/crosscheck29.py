"""Compare the four crossed reads against the original code, using a toy old estimator on a real tape."""

from base29 import torch, sha, save, HERE
import cross29 as V
import core29 as C
import read29 as R


@torch.no_grad()
def run():
    model, _, _ = C.constants(557)
    head = C.frame29.Estimate("active", 1.0)
    torch.nn.init.normal_(head.mass[-1].weight, std=0.15)
    torch.nn.init.normal_(head.change[-1].weight, std=0.12)
    arm = C.Arm("joint", power=1.0)
    tape = C.block([(10, 2, "good", 28439), (10, 3, "poor", 28439)], total=88)
    dates = torch.tensor([[18, 64, 72], [22, 69, 87]])
    history = R.replay(model, head, arm, tape, dates, interventions=["now"])
    options = R.answers(head, arm, tape, history, V.LABELS[:3])
    v, p = options["full"]
    shift = torch.randn(2, 3, 88, 2) * 0.2
    trail = torch.rand(2, 88).cumsum(1)
    options["earlier"] = shift, trail
    for other in ("deny", "now", "earlier"):
        options["pos_" + other] = options[other][0], p
        options["var_" + other] = v, options[other][1]
    call = lambda f, o: f(model, arm, tape, history, o, repeat=2, seed=1147, chunk=5, reveal=True)
    outputs = call(V.predict, options)
    truth = call(R.predict, {k: options[k] for k in [*V.LABELS[:3], "earlier"]})
    truth["pos_earlier"] = call(R.predict, {"earlier": (shift, 1000 * p)})["earlier"]
    d = R.B.clock(torch.arange(88))
    f = v[torch.arange(2)[:, None], dates]
    matrix = ((d[None, None] - d[dates][:, :, None]) @ f.mT).contiguous()
    truth["var_earlier"] = call(R.predict, {"earlier": (matrix, trail)})["earlier"]
    errors = {k: float((outputs[k] - v).abs().max()) for k, v in truth.items()}
    assert max(errors.values()) < 1.0e-5
    pos = float((outputs["earlier"] - outputs["pos_earlier"]).abs().max())
    scale = float((outputs["earlier"] - outputs["var_earlier"]).abs().max())
    assert pos > 0.0001 and scale > 0.0001
    print(errors, scale, pos)
    save(
        "crosscheck",
        dict(
            sources={k: sha(HERE / k) for k in ("crosscheck29.py", "cross29.py")},
            gap=errors,
            response_scale=pos,
            response_position=scale,
        ),
    )


if __name__ == "__main__":
    run()
