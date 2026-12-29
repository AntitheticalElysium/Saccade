"""CPU invariance and calibration checks only. This never reads the AP1 recovery file."""

import sys
import time
from context import torch, np, E, J, save, BASE
import panel, dry, assay, stage
from policy import Learners


def actors(net, cfg, dev):
    # Make all paths observable, including the otherwise zero proposal
    # classifier. No teaching, saved parents or fitted motors are modified.
    group = Learners(net, cfg, 8, watch=(0,), device=dev.type)
    for actor in group.nets.values():
        actor.eval().requires_grad_(False)
        actor.out.weight.normal_(0, 0.015)
        actor.correct.weight.normal_(0, 0.04)
        for a in actor.asks.values():
            a.back.weight.normal_(0, 0.015)
        actor.entries = 192
    return group.nets


@torch.no_grad()
def test(age=0):
    t = time.monotonic()
    dry.ref()
    dev = E.DEV = J.DEV = assay.pilot.dev = torch.device("cpu")
    net, cfg = dry.sample(age)
    net.eval().requires_grad_(False)
    net.denoiser.record_read.register_forward_pre_hook(lambda module, args: (args[0].float(),))
    nets = actors(net, cfg, dev)
    # Verify before/after, memory masking, and all 49+49 physical branches.
    e, ep, sites = next(q for q in assay.selected(cfg, "train", 18) if len(q[2]) == 2)
    data = assay.extract(net, cfg, ep, 0, sites)
    scores = {}
    print("world built", sites, int(time.monotonic() - t), flush=True)
    for s in sites:
        x = assay.sweep(net, cfg, nets["carry"], data, s, True)
        assert np.isfinite(x["logits"]).all()
        scores[s] = dict(control=x["checks"], ranges=np.ptp(x["logits"], axis=1).mean(1))
        print("swept", s, scores[s], round(time.monotonic() - t, 2), flush=True)
        if age:
            ck = stage.checkpoint(BASE / f"ckpt_{age:02d}.pt")
            pi = assay.eye(ck, "cpu")(torch.as_tensor(x["features"])[None])
            torch.testing.assert_close(pi.sum(1), torch.ones(1))
            scores[s]["spread"] = float(pi.std())
        assert x["checks"][2] < 1e-3
    # The two preceding demonstrations suffice to validate the panel route.
    a = panel.predict(nets, net, cfg, data[0], data[1], 64)
    assert a.shape == (56, 4, 3, 17)
    assert np.isfinite(a).all()
    save(
        f"sweep_test_{age}",
        dict(entries=192, steps=sites, results=scores, panel_shape=a.shape, cpu_seconds=time.monotonic() - t),
    )
    print("panel and causal path OK", flush=True)
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    test(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
