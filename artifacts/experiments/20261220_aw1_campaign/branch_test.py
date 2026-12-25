"""Independent online check. Time ordering, alternative crop exchangeability, caesura, gradients and forced fit."""

from net import RUN, torch, C, M, ckpt, Motor, save, np
from agent import Actor, Execution, Selector, randomness, retire
from coach import current, start, teach, random_teacher, credit_loss
import sys
from importlib import import_module


def trial(device):
    cpu = device.type == "cpu"
    if cpu:
        M.FunctionalMamba3.forward = import_module(
            "artifacts.experiments.20261119_increment_localization.localize"
        ).mamba3_cpu
    torch.manual_seed(591)
    n = 4
    ck = ckpt()
    m = M.M0(ck["cfg"])
    m.load_state_dict(ck["model"])
    m.eval().to(device)
    actor = Motor("revise").to(device)
    if not cpu:
        fitted = torch.load(RUN / "motors/latest.pt", map_location="cpu", weights_only=False, mmap=True)
        actor.load_state_dict(fitted["motor"]["revise"])
    else:
        # Only the CPU pilot, before any fitted head existed, needed synthetic nonzero paths.
        for p in actor.stream.layers:
            torch.nn.init.normal_(p.mod.weight, std=0.02)
        torch.nn.init.normal_(actor.correction.weight, std=0.01)
    eye = Selector("11", ck, device)
    with torch.no_grad():
        eye.keys[-1].weight.normal_(std=0.006)
        eye.action[-1].weight.normal_(std=0.005)
    s = Actor(m, dict(revise=actor), eye, device)
    env = Execution(s, n, graph=not cpu)
    ep = torch.ones(n, dtype=torch.long, device=device)
    prev = torch.full_like(ep, -1)
    pos = torch.zeros(n, 2, device=device, dtype=torch.long)
    obs = []
    stored = []
    r = 0.0
    ids = torch.arange(n, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not cpu):
        for k in range(12):
            rgb = torch.randint(256, (n, 63, 63, 3), device=device, dtype=torch.uint8)
            term = ep < 0
            reward = torch.arange(n, device=device).float() / 10
            first = (ids < 0) if k else (ids >= 0)
            act = torch.randint(17, (n,), device=device)
            pos = pos + torch.randint(-1, 2, (n, 2), device=device)
            command, ix, prob, z, bc, snap, pv = env.advance(
                rgb,
                reward,
                term,
                act,
                first,
                ep,
                pos,
                prev,
                torch.full_like(ep, k),
                randomness(n, 31001 + k, device),
                ids,
            )
            assert torch.equal(command, act)
            if k == 10:
                args = snap
                truth = bc.clone()
                choice = ix.clone()
                ref = z.clone()
            prev = act
        future = rgb, reward, term, pos, pv
        w, probe, eps = random_teacher(n, 4, 8412, device)
        w[:, 0] = choice
        target, phase, now = teach(s, args, future, w, probe, eps, True)
        r = float((phase.z - ref).abs().max())
        delta = float((now.bc.view(n, 4, 256)[:, 0] - truth).square().mean().sqrt())
        swapped, _ = teach(s, args, future, w.flip(-1), probe, eps)
        alt_err = float((swapped.flip(1) - target).abs().max())
        assert r < 0.01 and delta < 0.015 and alt_err < 0.015, (r, delta, alt_err)
        # Replace unavailable command with another. Choice, posterior and pre-action verification all hold.
        diff = list(args)
        diff[3] = (args[3] + 4) % 17
        z2 = start(s, diff)
        now2 = current(s, diff, z2, w)
        assert torch.equal(z2.z, phase.z)
        assert torch.equal(now.bc, now2.bc)
        assert torch.equal(now.policy["revise"], now2.policy["revise"])
        assert not torch.equal(now.nxt, now2.nxt)
        # No route from candidate calls into the chronological store.
        saved = env.state_dict()
        old = saved["W"].clone()
        teach(s, args, future, w, probe, eps)
        assert torch.equal(env.bank.W, old)
        ctl = Actor(m, s.bodies, eye, device, role="revise")
        assert torch.equal(ctl.step(args)[0], ctl.step(diff)[0])
    mask = torch.tensor([True, True, False, False], device=device)
    first, report = credit_loss(eye, target, phase, w, mask)
    shadow = target.clone()
    shadow[~mask, :, 2] = 1e5
    clean, _ = credit_loss(eye, shadow, phase, w, mask)
    torch.testing.assert_close(clean, first)
    first.backward()
    norm = lambda z: float(torch.norm(z.grad))
    h = [norm(eye.plan.weight), norm(eye.action[-1].weight), norm(eye.keys[-1].weight)]
    assert (
        min(h) > 0
        and all(p.grad is None for p in actor.parameters())
        and all(p.grad is None for p in m.parameters())
    )
    opt = torch.optim.AdamW(eye.parameters(), lr=0.0005)
    eye.norm_motor.fill_(float(target[mask, :, 2].std(1).mean().clamp_min(0.01)))
    a = []
    for k in range(32):
        opt.zero_grad(set_to_none=True)
        loss, info = credit_loss(eye, target, phase, w, mask)
        loss.backward()
        opt.step()
        a.append(info["motor_mse"])
    print("fit", a[0], a[-1], "signal", float(target[mask, :, 2].std(1).mean()), flush=True)
    assert min(a[-5:]) < a[0]
    res = dict(
        device=str(device),
        grad=h,
        swap=alt_err,
        posterior=delta,
        look=r,
        action_leak=0,
        write_leak=0,
        loss_a=a[0],
        loss_b=a[-1],
    )
    save("branches_" + str(device), res)
    print(res, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    trial(torch.device(sys.argv[1]))
