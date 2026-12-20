"""Layer-by-layer reference interventions. A stream update is made before the next world block."""

from tape import torch, world, RUN, packet, save, GR, C, guard, load
from tokens import Eye


def test():
    torch.set_num_threads(2)
    guard()
    m, _ = world()
    torch.manual_seed(9217)
    z = torch.load(RUN / "raw_train.pt", map_location="cpu", weights_only=True)
    data = load("train", "x")
    x = torch.tensor(data[:608]).float()
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(0.02)
    eye = Eye("intent")
    plain = Eye("plain")
    plain.base.load_state_dict(eye.base.state_dict())
    h, k = packet(m, z)
    assert not k.requires_grad
    feat = (GR.take_windows(h, C.WIN) - mu) / sd
    q = torch.randn(len(k), 17).softmax(-1).requires_grad_(True)
    a = eye(feat, k, q)
    assert torch.equal(a, plain(feat))
    # Test active nonzero weights too, otherwise equality could be vacuous.
    with torch.no_grad():
        eye.base.head[-1].weight.normal_(std=0.08)
        eye.out.weight.normal_(std=0.05)
    ref = eye(feat, k, q)
    stream = eye.token
    state = stream.first.expand(len(k), -1) + eye.plan(q.detach())
    order = []

    def advance(i, wq, kv):
        nonlocal state
        order.append(i)
        state = stream.blocks[i](state, kv, wq)

    other, d = packet(m, z, advance)
    exact = eye.finish((GR.take_windows(other, C.WIN) - mu) / sd, stream.end(state))
    assert order == list(range(8)) and torch.equal(other, h) and torch.equal(k, d)
    torch.testing.assert_close(exact, ref, rtol=1.0e-4, atol=1.0e-5)
    storage = eye(feat.half().float(), k.half(), q)
    err = (storage - ref).abs()
    assert err.max() < 0.01
    loss = ref.square().mean()
    loss.backward()
    grads = [float(l.query.weight.grad.norm()) for l in stream.blocks]
    assert min(grads) > 0 and q.grad is None and all(p.grad is None for p in m.parameters())
    wrong = eye(feat, k, q.roll(1, 0))
    assert (wrong - ref).abs().max() > 0.0001
    save(
        "parity",
        dict(
            masked_logits_max=float((exact - ref).detach().abs().max()),
            cached_logits_max=float(err.detach().max()),
            grads=grads,
            world_unchanged=True,
            proposal_detached=True,
            zero_start=True,
            order=order,
        ),
    )
    print("passed", grads)


if __name__ == "__main__":
    test()
