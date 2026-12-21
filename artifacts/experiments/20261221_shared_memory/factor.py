"""Complete the fourth attention × gate cell. The writer uses the successor, no direct reward labels."""

from revised import B, S, torch, DEV, np, setup, cache, seeds, assess, copy, STEPS, guard, Gates
import sys, math
import torch.nn.functional as F

tag = "state+positive"


class Positive(Gates):
    def forward(self, m, x, first, y, reward, dead, act, state, mode):
        h = self.n(x[:, :, 0])
        q = self.query(h).softmax(2)
        k = self.key(self.n(x[:, :, 1])).softmax(2)
        v = self.value(x[:, :, 5]).softmax(2)
        s = F.logsigmoid(self.strength(F.layer_norm(x[:, :, 5], (256,))).squeeze(2))
        f = F.logsigmoid(self.forget(F.layer_norm(x[:, :, 0], (256,))).squeeze(2))
        if self.switch == "off":
            s, f = s * 0, f * 0
        t = first.size(1)
        packet = k, v, first, s, f
        if state is None:
            state = tuple(z[:, :0] for z in packet)
        ks, vs, life, strength, fade = [torch.cat(pair, 1) for pair in zip(state, packet)]
        nxt = tuple(z.detach() for z in (ks, vs, life, strength, fade))
        life = life.long().cumsum(1)
        n = life.shape[1]
        old = life[:, -t:, None] > life[:, None]
        ready = (
            torch.arange(n, device=DEV)[None, None, :] < torch.arange(n - t, n, device=DEV)[None, :, None] - 5
        )
        ok = (ready & ~old) if mode == "cut" else (ready | old)
        if mode == "deny":
            ok = ok & False
        cum = fade.cumsum(1)
        weight = strength[:, None, :] + (cum[:, -t:, None] - cum[:, None, :])
        a = (q @ ks.transpose(1, 2)) * weight.masked_fill(~ok, -torch.inf).exp()
        reply = (a / a.sum(2, keepdim=True).clamp_min(1e-12)) @ vs
        msg = self.read(torch.cat([h, 16 * ((reply + 1.0e-9).sqrt() - math.sqrt(1.0e-9))], 2))
        return 0, msg, nxt


@torch.no_grad()
def check(m, d):
    net = Positive(tag).to(DEV)
    state = torch.load(cache / "percept+latent+balanced_53782.pt", map_location=DEV, weights_only=True)
    dd = net.load_state_dict(state, strict=False)
    assert not dd.unexpected_keys and all(
        k.split(".")[0] in ("toq", "tok", "strength", "forget") for k in dd.missing_keys
    )
    net.eval()
    net.switch = "off"
    v, _ = S.run_epoch(m, net, d)
    ref = np.load(cache / "percept+latent+balanced_53782.npz")["intact"]
    err = abs(v - ref)
    res = dict(mean=float(err.mean()), max=float(err.max()), net=float(np.mean(v - ref)))
    print("off reference", res, flush=True)
    S.save("off_reference", res)
    # Read agreement on the full 5,000-step tape, before the reduced-precision recurrent stack.
    latent = S.Read("percept+latent").to(DEV).eval()
    latent.load_state_dict(state)
    r1 = r2 = None
    mx = []
    av = []
    for t in range(0, 5000, 128):
        sl = slice(0, 12), slice(t, t + 128)
        x = d.h[sl].to(DEV, dtype=torch.float32)
        args = m, x, d.first[sl], d.y[sl], d.r[sl], d.dead[sl], d.act[sl]
        _, left, r1 = net(*args, r1, "intact")
        _, right, r2 = latent(*args, r2, "intact")
        mx.append((left - right).abs().max())
        av.append((left - right).abs().mean())
    res.update(peak_msg=float(torch.stack(mx).max()), mean_msg=float(torch.stack(av).mean()))
    print("message match", res, flush=True)
    assert res["mean_msg"] < 0.00001 and abs(res["net"]) < 0.0001
    S.save("off_reference", res)


def run():
    setup()
    m = S.I.model("control", DEV)
    d = S.dataset(m, 37, 41)
    check(m, d)
    S.getnet = Positive
    tr = B.populate(m, True)
    for s in seeds:
        S.fit(m, tr, d, tag, s)
    del tr, d
    fresh = B.populate(m, False)
    roll = copy(S.run_epoch, {}, [("5000", str(STEPS))])
    z = {}
    with torch.no_grad():
        for s in seeds:
            net = Positive(tag).eval().to(DEV)
            net.load_state_dict(
                torch.load(S.path(tag, s).with_suffix(".pt"), map_location=DEV, weights_only=True)
            )
            for mode in ("intact", "cut"):
                a, _ = roll(m, net, fresh, mode)
                z.setdefault(mode, []).append(a)
    np.savez_compressed(cache / "factor.npz", **{k: np.stack(v) for k, v in z.items()})


def grade():
    alt = "percept+latent+balanced"
    none = "percept+none+balanced"
    assess.grade("factor", [tag, alt, none, "state"], [(tag, alt), (tag, none), (tag, "state")], seeds)
    q = np.load(cache / "revised.npz")
    p = np.load(cache / "prospective.npz")
    x = np.load(cache / "factor.npz")
    weights = np.random.default_rng(18505).multinomial(24, np.full(24, 1 / 24), 10000)
    mix = {}
    data = {}
    contrasts = {
        "gates": x["intact"] - p[alt],
        "access": x["intact"] - x["cut"],
        "increment": x["intact"] - p[none],
        "positive_vs_softmax": x["intact"] - q["state_intact"],
        "interaction": x["intact"] - p[alt] - q["state_intact"] + q["state+nogates_intact"],
    }
    for name, y in contrasts.items():
        z = y.astype(float).sum(3).mean(2).reshape(3, 4, 24)
        row = {}
        for role, v in zip(
            ["standard", "clocks", "damage", "both", "all"], [*z.transpose(1, 0, 2), z.mean(1)]
        ):
            data[name + "__" + role] = v
            row[role] = dict(
                mean=float(v.mean()),
                ci=np.quantile(weights @ v.mean(0) / 24, [0.0125, 0.9875]).tolist(),
                seeds=v.mean(1).tolist(),
            )
        mix[name] = row
    np.savez_compressed(S.R / "factor_test.npz", **data)
    S.save("factor_test", mix)


if __name__ == "__main__":
    if "grade" not in sys.argv:
        run()
    grade()
