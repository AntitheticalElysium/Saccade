"""Test one real trajectory, including the transition to reading earlier memories."""

from context import E, J, D, np, torch, save, BASE
import dataclasses, sys, time
from play import Sight, Player
import stage, check_assay, dry


@torch.no_grad()
def playcheck(age=0):
    start = time.monotonic()
    dry.ref()
    E.DEV = J.DEV = dev = torch.device("cpu")
    m, cfg = dry.sample(age)
    m.requires_grad_(False).eval()
    m.denoiser.record_read.register_forward_pre_hook(lambda _m, args: (args[0].float(),))
    nets = check_assay.actors(m, cfg, dev)
    ck = None if age == 0 else stage.checkpoint(BASE / f"ckpt_{age:02d}.pt")
    sight = Sight(m, ck, "predictive" if age else "uniform")
    ep = next(e for e in D.load_split(cfg)["dev"] if e.T >= 71 and not e.world)
    life, bank = E.lived(m, cfg, [dataclasses.replace(ep, T=69)], 0)
    c = life["c"]
    report = {}
    for kind, net in nets.items():
        length = 70 if kind == "carry" else 8
        s = Player(m, cfg, net, sight, 1, length, entries=156)
        residual = []
        for t in range(length):
            index = c["fixation"][0, t]
            k = ((index[0] - 1) * 7 + index[1] - 1).view(1)
            # This compares the live motor with a full recomputation and a
            # shared stream, including the whole underlying belief and tape.
            a, h, crop, out = s.advance(
                c["frames"][:, t],
                c["reward"][:, t],
                c["terminated"][:, t],
                c["position"][:, t],
                forced=c["action"][:, t],
                fixation=k,
                verify=True,
            )
            assert torch.isfinite(h).all() and torch.equal(crop, k)
            residual.append(float((out - life["after"][:, t]).abs().max()))
        assert max(residual) < 0.01, residual
        cur, p = s.st.split(s.f, slice(8, 8 + length - 1))
        old, q = bank.split(s.f, slice(8, 8 + length - 1))
        drifts = {}
        for name in cur:
            assert torch.equal(p[name], q[name])
            drifts[name] = float((cur[name].float() - old[name].float()).abs().max())
            if name in ("executed", "command", "moved", "came"):
                assert drifts[name] == 0
        assert max(drifts.values()) < 0.02
        info = report[kind] = dict(steps=length, shape_max=np.max(s.errors, 0), body=max(residual), fields=drifts)
        print(kind, info, round(time.monotonic() - start, 2), flush=True)
        if kind == "carry":
            assert len(s.errors) > 64 and s.clock == 70
    assert not torch.cuda.is_initialized()
    save("playback_" + str(age), report)


if __name__ == "__main__":
    playcheck(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
