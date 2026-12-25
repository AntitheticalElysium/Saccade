"""Detached full-context policies versus canonical AP1 teacher-forced sequence. Test across an episode cut."""

from net import torch, nn, M, C, GR, CK, ckpt, Motor, save, np
from views import Tap, WorldPacket
from context import Split, join
import sys


@torch.no_grad()
def test(device):
    torch.set_num_threads(2)
    torch.manual_seed(10441)
    ck = ckpt()
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    m = m.to(device).eval().requires_grad_(False)
    split = Split(m, device)
    den = m.denoiser
    prior = Motor("prior").to(device)
    motor = Motor("post").to(device)
    for net in [prior, motor]:
        for layer in net.stream.layers:
            layer.mod.weight.normal_(std=0.03)
    b = 3
    n = 13
    seq = lambda *shape: torch.randn(b, n, *shape, device=device)
    x = seq(81, 16), seq(9, 64), seq(8)
    pos = torch.randint(-8, 8, (b, n, 2), device=device)
    fix = torch.randint(1, 8, (b, n, 2), device=device)
    c = torch.full((b, n), M.shortcut_code(7, 3, 8), device=device, dtype=torch.long)
    ctrl = torch.randint(17, (b, n), device=device)
    bp, bc = seq(256), seq(256)
    episode = torch.ones_like(ctrl)
    episode[0, 5:] = 2
    episode[1, 10:] = 3
    valid = torch.ones_like(episode, dtype=torch.bool)
    r0 = seq(81, den.record_read[0].in_features)
    pv = seq(4, 82, den.place.c)
    pm = M.PlaceReads(den.place, {j: den.place.tokens(pv[:, :, j].flatten(2), fix) for j in range(4)})
    hidden = []
    h = den.final_norm.register_forward_hook(lambda mod, inputs, out: hidden.append(out))
    with Tap(m) as tap:
        truth = den(x, c, ctrl, (m.belief.memory(bp), r0), fix, episode, valid, place=pm, pos=pos)
    h.remove()
    packet = WorldPacket(den, tap.cached, tap.condition, episode, valid, bp, bc)
    hist = split.blank(b, torch.float32)
    ids = torch.full((b, 4), -1, device=device, dtype=torch.long)
    ix = torch.arange(b, device=device)
    logs = []
    for t in range(n):
        past = split.prefix(hist, ids, episode[:, t])
        pre = split.before(
            x[0][:, t], x[2][:, t], r0[:, t], bp[:, t], pos[:, t], ctrl[:, t], pv[:, t], past, c[:, t]
        )
        post = split.after(pre, x[1][:, t], fix[:, t], pos[:, t], ctrl[:, t], pv[:, t], past, c[:, t])
        feat = GR.take_windows(hidden[0][:, t, :81], split.w)
        args = packet.subset((ix, torch.full_like(ix, t)))
        p = prior.before(pre.reads, pre.c, bp[:, t])
        u = motor.after(post.reads, post.c, bc[:, t])
        measures = [
            (feat - pre.feat),
            (truth[1][:, t] - post.out),
            prior.logits(p) - prior(*args)[1],
            motor.logits(u) - motor(*args)[1],
        ]
        logs.append([float(z.abs().max()) for z in measures])
        hist = split.next(hist, post.new)
        ids = torch.cat([ids[:, 1:], episode[:, t, None]], 1)
    err = np.max(logs, 0)
    print("max", err, flush=True)
    assert max(err) < 0.0003
    save(
        "context_check",
        dict(maxima=err.tolist(), n=b * n, device=device, metrics=["features", "fine", "prior", "post"]),
    )


if __name__ == "__main__":
    test("cpu")
