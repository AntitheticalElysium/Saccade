"""Check the physical follow-ups on CPU without scoring the trained models."""

import json
from base29 import torch, save, HERE, sha
import core29 as C
import change29 as D
import walls29 as W
import risk_transfer as RT
import after29 as A
import eligible29 as O
import credit_probe as K


def test():
    torch.manual_seed(4288)
    c = json.loads((HERE / "wall_inputs.json").read_text())
    # A literal stepped pair of world and camera controls with the old parent model.
    key = min(c["data"], key=lambda z: c["data"][z]["time"])
    entry = c["data"][key]
    pair = entry["g"], entry["j"], entry["time"], key, entry
    net, _, _ = C.constants(475)
    head = C.frame29.Estimate("active", power=1.0)
    parent = C.Arm("parent", power=1.0)
    base, alt, mask = W.branch(*pair, "good")
    torch.nn.init.normal_(head.mass[-1].weight, std=0.12)
    torch.nn.init.normal_(head.change[-1].weight, std=0.08)
    batch = 1
    # Same arbitrary one-lane history with the last uncertainty parameters nonzero.
    tape = C.block([(20, 4, "good", 28439)], total=960)
    post = torch.randn(batch, 960, 256)
    risk = O.compute(head, tape[1]["body"], post)[0]
    h = torch.randn(batch, 960, 2, 24) * 0.04
    issue = dict(posterior=post, noise=risk.detach(), field=h, estimate=h)
    _, diff, gap = K.exact(head, tape, issue, True)
    assert diff < 5.0e-5 and gap < 1.0e-6
    print("old gradients", diff, gap, flush=True)
    # Four short arithmetic checks against the dense reference.
    b = 2
    data = C.block([(136, 0, "regain", 28439), (136, 1, "regain", 28439)])
    shot = torch.as_tensor(D.QUESTION)[None, :, None].expand(b, -1, -1) + 500
    days = shot - torch.as_tensor(D.DURATION)[None, None]
    risk = 0.00001 + torch.rand(b, 1001) * 0.001
    state = (torch.randn(b, 1001, 2, 24) * 0.1, risk.cumsum(1))
    arg = (days, shot, dict(noise=risk), data, state)
    raw = D.measure(*arg)
    same = D.measure(*arg, [0, 1, 1, 0])
    ident = float((same - raw).abs().max())
    assert ident < 0.0001
    u = state[0]
    full = C.B.Update(torch.cat([u, u[:, -1:]], 1), state[1], 0, None, None, risk)
    _, pred, target, sig, _ = C.B.movement(full, data[1]["pose"], data[2])
    ix = (torch.arange(2)[:, None, None], shot, days)
    e = float((raw[..., 0] - (pred[ix] - target[ix]).norm(dim=-1)).abs().max())
    v = float((raw[..., 1] - sig[ix].sqrt()).abs().max())
    assert e < 1.0e-5 and v < 1.0e-5
    print("recovery", e, v, ident, flush=True)
    outputs = W.deliver(net, head, parent, *pair, "good")
    assert torch.equal(torch.as_tensor(outputs["pred"][-1, 0]), torch.as_tensor(outputs["pred"][-1, 1]))
    save(
        "held_checks",
        dict(
            version=sha(__file__),
            wall=entry,
            shape=outputs["pred"].shape,
            placement=e,
            physical_scale=v,
            identity=ident,
            extra=diff,
            replay=gap,
        ),
    )
    print("physical", entry["time"], outputs["pred"].shape, flush=True)


if __name__ == "__main__":
    test()
