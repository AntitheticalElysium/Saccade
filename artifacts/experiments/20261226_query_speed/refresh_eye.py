"""Does the live eye actually get the rows the learner gets? Only throwaway copies."""

from base import M, DIR, TR, WORLD, BASE, torch, D
from saccade.gaze_credit import Credit
from saccade import gaze_rollout as GR
import json, numpy as np
from variants import install


class Observe(Credit):
    def __init__(self, chunk, pre, device):
        ix = np.array([[0, pre + t] for t in (30, 62, 65, 130, 202, 241)])
        super().__init__(chunk, ix, 1, device)
        self.start = pre
        self.pred = []
        self.index = []

    def before(self, t, state, b):
        self.pred.append(b.clone())
        self.index.append(state[-1].born.clone())
        return super().before(t, state, b)


@torch.no_grad()
def test(ck, cfg, m, chunk, mix, mode):
    pre = cfg["data"]["context_prefix"]
    b, n = chunk["valid"].shape
    dev = torch.device("cuda")
    c = TR.tensors(chunk, dev)
    f = ck["fixation_controller"]
    h = GR.LookHead(2 * m.denoiser.W, cfg["fixation"]["predictive_eye"]["hidden"]).cuda()
    h.load_state_dict(f["candidate"])
    a = GR.Rollout(
        m, h, f["mean"].cuda(), f["std"].cuda(), torch.tensor(0.125, device=dev), torch.tensor(mix, device=dev), 32, True
    )
    st = m.denoiser.place.store(b, n + 8, dev, blank=pre)
    cache = torch.zeros(b, pre + 1, 256, device=dev)
    record = m.record.zero(b, dev)
    carry = m.belief.initial(b, dev)
    past = m.belief.recollection.past(st, n + 8)
    obs = Observe(chunk, pre, dev)
    u = torch.rand(b, n - pre, device=dev, dtype=torch.float64, generator=torch.Generator(dev).manual_seed(1))
    with install(mode):
        choice, prob = a(c, pre, (*carry[:-1], past), cache, record, u, 7, 881, obs)
        actual = torch.stack(obs.pred, 1) * (~c["first"][:, pre:])[..., None]
        fresh = {**chunk, "fixation": chunk["fixation"].copy()}
        fresh["fixation"][:, pre:] = M.CENTRES.numpy()[choice.cpu().numpy()]
        aside = []
        with torch.random.fork_rng():
            torch.manual_seed(19)
            TR.p1_losses(m, fresh, carry, cache, cfg, np.zeros(b, bool), 0, record, st, aside=aside)
        expected = aside[0]["before"]
        gap = (actual - expected).square().mean((0, 2)).sqrt() / expected.square().mean().sqrt()
        idx = torch.stack(obs.index, 1)
        count = (idx >= 0).sum(-1)
        history = []
        for t in (0, 64, 128, 192):
            if t == 0 or "refresh" not in mode:
                assert (count[:, t] == 0).all()
            else:
                past = c["world"][:, pre : pre + t]
                ok = past == past[:, -1:]
                assert torch.equal((idx[:, t, pre : pre + t] >= 0), ok)
                assert torch.equal(ok.sum(-1), count[:, t])
            history.append(count[:, t].tolist())
        peaks = float(gap.max())
        result = dict(mode=mode, mixture=mix, step_max=peaks, gap=float(gap.mean()), admitted=history)
        print(result)
        assert torch.isfinite(gap).all() and peaks < 0.03
        return result, choice.cpu(), prob.cpu(), actual.cpu(), torch.stack([v[2] for v in obs.snap.values()]).cpu()


if __name__ == "__main__":
    TR.pin_kernels()
    ck = torch.load(BASE / "ckpt_02.pt", weights_only=False, mmap=True, map_location="cpu")
    cfg = ck["cfg"]
    m = M.M0(cfg).eval().cuda()
    m.load_state_dict(ck["model"])
    eps = D.load_split(cfg)["train"]
    streams = TR.WA.Lessons(
        eps, 2, cfg["data"]["context_prefix"], seed=1, sensor=cfg["memory"].get("sensor"), corpora=cfg["data"]["corpora"]
    )
    c = streams.next(256)
    reports = []
    for mix in (0.0, 0.8):
        for tag in ("base", "refresh"):
            a = test(ck, cfg, m, c, mix, tag)
            b = test(ck, cfg, m, c, mix, tag + "+shadow")
            reports.extend([a[0], b[0]])
            for u, v in zip(a[1:], b[1:]):
                torch.testing.assert_close(u, v, rtol=0, atol=0)
            (DIR / f"eye_check_{WORLD}.json").write_text(json.dumps(reports, indent=1, allow_nan=False) + "\n")
