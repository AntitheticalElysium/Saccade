"""Component check of the revised write and forget terms. The encoder is the frozen H3."""

from pathlib import Path
import study as S
from study import torch, nn, math, np, F, cache, setup, sys, DEV
import bridge


class Gates(S.Read):
    def __init__(self, tag):
        super().__init__("softmax+percept+latent" if "state" in tag else "softmax+percept")
        self.tag = tag
        self.forget = nn.Linear(256, 1)
        self.strength = nn.Linear(256, 1)
        self.switch = "on"
        self.observe = False
        self.stats = []
        with torch.no_grad():
            p = 0.99 if "short" in tag else math.exp(-0.01 / 5000)
            for op, initial in [(self.strength, 0.99), (self.forget, p)]:
                op.bias.fill_(math.log(initial / (1 - initial)))
                op.weight.zero_()

    def forward(self, m, x, first, y, reward, dead, act, state, mode):
        h = self.n(x[:, :, 0])
        q = self.toq(h) / math.sqrt(32)
        k = self.tok(self.n(x[:, :, 1]))
        s = F.logsigmoid(self.strength(F.layer_norm(x[:, :, 5], (256,))).squeeze(2))
        f = F.logsigmoid(self.forget(F.layer_norm(x[:, :, 0], (256,))).squeeze(2))
        if self.observe:
            self.stats.append(torch.stack([s.detach(), f.detach()], 2).cpu().numpy())
        if "nogates" in self.tag:
            s, f = s * 0, f * 0
        if self.switch in ("no_strength", "off"):
            s = s * 0
        if self.switch in ("no_fade", "off"):
            f = f * 0
        v0 = self.value(x[:, :, 5]).softmax(2) if "state" in self.tag else F.one_hot(y, 256).float()
        b, t = first.shape
        if state is None:
            state = (k[:, :0], v0[:, :0], first[:, :0], s[:, :0], f[:, :0])
        life = torch.cat([state[2], first], 1)
        ys = torch.cat([state[1], v0], 1)
        ks = torch.cat([state[0], k], 1)
        strength = torch.cat([state[3], s], 1)
        fade = torch.cat([state[4], f], 1)
        nxt = tuple(v.detach() for v in (ks, ys, life, strength, fade))
        l = life.long().cumsum(1)
        prev = l[:, -t:, None] > l[:, None, :]
        n = l.size(1)
        timed = (
            torch.arange(n, device=DEV)[None, None, :] < torch.arange(n - t, n, device=DEV)[None, :, None] - 5
        )
        valid = (timed & ~prev) if mode == "cut" else timed | prev
        if mode == "deny":
            valid = valid & False
        # i counts the completed transition. Delay is counted from the arrival of y_i.
        cum = fade.cumsum(1)
        attn = q @ ks.transpose(1, 2) + strength[:, None, :] + (cum[:, -t:, None] - cum[:, None, :])
        w = attn.masked_fill(~valid, -1e20).softmax(-1) * valid
        v = w @ ys
        msg = self.read(torch.cat([h, 16 * ((v + 1.0e-9).sqrt() - math.sqrt(1.0e-9))], 2))
        return 0, msg, nxt


def main():
    setup()
    m = S.I.model("control", DEV)
    d = S.dataset(m, 37, 41)
    S.getnet = Gates
    tr = S.dataset(m, 28, 37)
    for tag in ["gated", "gated+short"]:
        S.fit(m, tr, d, tag, 53782)
        net = Gates(tag).to(DEV).eval()
        net.load_state_dict(
            torch.load(S.path(tag, 53782).with_suffix(".pt"), map_location=DEV, weights_only=True)
        )
        answers = {}
        with torch.no_grad():
            for mode in ("on", "no_strength", "no_fade", "off"):
                net.switch = mode
                net.observe = mode == "on"
                answers[mode], _ = S.run_epoch(m, net, d)
            q = np.concatenate(
                [np.concatenate(net.stats[i : i + 40], axis=1) for i in range(0, len(net.stats), 40)]
            )
            assert q.shape == (96, 5000, 2)
            np.testing.assert_array_equal(
                answers["on"], np.load(S.path(tag, 53782).with_suffix(".npz"))["intact"]
            )
            np.savez_compressed(cache / (tag + "_terms.npz"), **answers, gate=q)
            print(
                tag,
                "mass",
                float(np.exp(q[:, :, 0]).mean()),
                "retention",
                np.percentile(q[:, :, 1].sum(1), [5, 50, 95]),
                flush=True,
            )


if __name__ == "__main__":
    main()
