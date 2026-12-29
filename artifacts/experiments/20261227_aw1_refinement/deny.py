"""Does looking back help a motor actually playing? All outputs are local to this study."""

from context import torch, np, TR, E, J, DIR, save, D
from play import Player, Sight
import classic, panel, dataclasses, time, sys

ARMS = [("carry", "direct"), ("carry", "all"), ("carry", "recent"), ("carry", "thinned"), ("packed", "direct")]


class Limited(Player):
    def restrict(self, mode):
        self.mode = mode
        self.counts = []
        return self

    def _offer(self, seen):
        z = super()._offer(seen)
        key, values, scale = z
        lane, row, cell, ok = self.motor.drawn
        if self.mode == "all":
            # Existing rows were made inaccessible for this observation.
            assert not ok.any() and not (self.carry[-1].born >= 0).any()
        elif self.clock:
            assert ok.all()
        if self.mode in ("all", "direct"):
            return key[:, :1].contiguous(), values[:, :1].contiguous(), scale
        if self.mode == "intact":
            return z
        assert self.mode in ("recent", "thinned")
        keep = ok & (row >= self.st.t - 64)
        if self.clock > 0:
            assert torch.all(row < self.st.t)
        self.counts.append(keep.sum(-1))
        if self.mode == "thinned":
            keep = keep.roll(keep.shape[1] // 2, dims=1)
        # This is the real invalid-entry feature. Its matched coefficient
        # in every question is one. The null slot itself stays unchanged.
        key[:, 1:, self.motor.D + 1].masked_fill_(~keep, -1.0e4)
        return key, values, scale

    def advance(self, *args, **kw):
        if self.mode != "all":
            return super().advance(*args, **kw)
        before = self.st.t
        old = self.st.world[:, :before].clone()
        self.st.world[:, :before].fill_(-1)
        try:
            return super().advance(*args, **kw)
        finally:
            self.st.world[:, :before].copy_(old)

    def full(self, c, x, fix, mem):
        if self.mode == "all" and self.clock in (0, 8, 64, 65):
            cut = self.st.t
            parts = self.st.candidates(
                self.stream.flatten(),
                torch.full_like(self.stream.flatten(), cut),
                c["position"].flatten(0, 1),
                c["world"].flatten(),
                c["episode"].flatten(),
                cut,
            )
            assert not (parts[2][:, 1] != 0).any()
        return super().full(c, x, fix, mem)


@torch.no_grad()
def fixture():
    import dry, check_assay

    dry.ref()
    dev = E.DEV = J.DEV = torch.device("cpu")
    m, cfg = dry.sample(2)
    m.requires_grad_(False).eval()
    m.denoiser.record_read.register_forward_pre_hook(lambda mod, args: (args[0].float(),))
    net = check_assay.actors(m, cfg, dev)["carry"]
    ep = next(e for e in D.load_split(cfg)["dev"] if e.T >= 80 and not e.world)
    life, st = E.lived(m, cfg, [dataclasses.replace(ep, T=71)], 0)
    c = life["c"]
    metrics = {}
    masks = {}
    time0 = time.monotonic()
    gaze = Sight(m, None, "uniform")
    for mode in ("intact", "direct", "all", "recent", "thinned"):
        bot = Limited(m, cfg, net, gaze, 1, 72, seed=309, entries=240).restrict(mode)
        outcome = []
        for t in range(72):
            idx = c["fixation"][0, t]
            ix = ((idx[0] - 1) * 7 + idx[1] - 1).view(1)
            _, logits, _, post = bot.advance(
                c["frames"][:, t],
                c["reward"][:, t],
                c["terminated"][:, t],
                c["position"][:, t],
                forced=c["action"][:, t],
                fixation=ix,
            )
            outcome.append(torch.cat([logits, post], 1))
        responses = torch.cat(outcome, 0)
        assert torch.isfinite(responses).all()
        assert not (bot.st.world[:, 8 : bot.st.t] < 0).any()
        if mode == "intact":
            base = responses
            ref = bot.st.world[:, : bot.st.t].clone()
        torch.testing.assert_close(bot.st.world[:, : bot.st.t], ref, atol=0, rtol=0)
        gap = abs(responses - base)
        assert gap[0].max() == 0
        if mode in ("recent", "thinned"):
            assert gap[:65].max() == 0
            masks[mode] = torch.stack(bot.counts)
        if mode != "intact":
            assert gap[:, :17].max() > 0
        if mode == "all":
            assert gap[:, 17:].max() > 0 and gap[:64, 17:].max() == 0.0
        else:
            assert gap[:, 17:].max() == 0
        metrics[mode] = dict(max_logit=gap[:, :17].max().item(), max_body=gap[:, 17:].max().item())
        print(mode, metrics[mode], round(time.monotonic() - time0, 2), flush=True)
    torch.testing.assert_close(masks["recent"], masks["thinned"], atol=0, rtol=0)
    assert not torch.cuda.is_initialized()
    save("deny_fixture", dict(counts=masks["recent"].numpy(), checks=metrics))


@torch.no_grad()
def run(tag, batches, n=16):
    TR.pin_kernels()
    torch.cuda.set_per_process_memory_fraction(0.85)
    cfg, m, nets, ck = panel.read(tag)
    ident = TR.file_sha256(DIR / tag / "actors.pt")
    base = DIR / tag / f"classic_{n}"
    sim = classic.simulator(n)
    start = time.monotonic()
    for b in range(batches):
        tape = classic.keys(sim[1], b, n)
        for arm, mode in ARMS:
            dest = base / f"{arm}_{mode}_{b}.npz"
            if dest.is_file():
                with np.load(dest) as old:
                    assert str(old["parent"]) == ident
                continue
            gaze = Sight(m, ck, "predictive")
            agent = Limited(m, cfg, nets[arm], gaze, n, classic.H, seed=3998 + b, entries=8192).restrict(mode)
            r = classic.trial(sim, tape[0], tape[1:], controller=agent, verify=(b == 0))
            with np.load(base / f"{arm}_predictive_{b}.npz") as actual:
                assert str(actual["parent"]) == ident
                length = 65 if mode in ("recent", "thinned") else 1
                for k in ("gaze", "action", "reward", "valid", "move"):
                    np.testing.assert_array_equal(actual[k][:, :length], r[k][:, :length])
            count = torch.stack(agent.counts).cpu().numpy().T if agent.counts else np.zeros((n, 0))
            if mode == "thinned":
                with np.load(base / f"{arm}_recent_{b}.npz") as other:
                    np.testing.assert_array_equal(count, other["keep"])
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, **r, keep=count, parent=ident, seed=b, control=np.asarray(agent.errors))
            dest.with_suffix(".tmp").replace(dest)
            print(tag, b, arm, mode, round(time.monotonic() - start, 1), flush=True)
            del agent, gaze


if __name__ == "__main__":
    if sys.argv[1] == "test":
        fixture()
    else:
        run(sys.argv[1], int(sys.argv[2]))
