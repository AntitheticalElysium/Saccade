"""Validation on GPU with new independent dream tapes, exact command and simulator-key pairing.
The auxiliary MTP forecast is a policy-dependent comparison and sees only the first command.
"""

from saccade import model as M
import sys
from unittest.mock import patch
import numpy as np
import torch
from .monitor import check_card


def rng(key):
    return torch.Generator(device="cuda").manual_seed(key)


@torch.no_grad()
def run():
    check_card()
    native = M.FunctionalMamba3.forward
    from .base import C, R, OUT, output, plans, save
    from saccade.eval.ap1 import sample_fixation

    M.FunctionalMamba3.forward = native
    R.CPU = torch.device("cuda")
    R.rng = rng
    m, cfg, ctl = C.make()
    data = C.Data()
    E = C.eye(m, ctl, "published")
    m = m.cuda()
    E.context = cfg["edm"]["shortcut"]["context_signal"]
    E.head = E.head.cuda()
    for k in ["mean", "std", "temperature", "mixture", "centres", "windows"]:
        setattr(E, k, getattr(E, k).cuda())
    E.rotary = tuple(x.cuda() for x in E.rotary)
    den = m.denoiser
    b = m.belief
    out = m.outcome
    prior = C.prior().cuda()
    a = plans(np.load(C.OLD / "stochastic.npz")["actions"])
    specs = [(data.idx[r["key"]], r["offset"]) for r in C.read(C.OLD / "extra_games.json")]
    bs = 16
    older = "--older" in sys.argv
    draws = 2 if older else 8
    if older:
        history = torch.load(OUT / "older.pt", map_location="cpu", weights_only=True)
        assert history["ep"] == [e for e, t in specs]

    for start in range(0, 192, bs):
        name = ("older" if older else "multi") + f"{start:03d}"
        if (OUT / (name + ".npz")).exists():
            continue
        check_card()
        c = {k: v.cuda() for k, v in data.gather(specs[start : start + bs], 111).items()}
        commands = torch.tensor(a[start : start + bs], device="cuda").long()
        assert torch.equal(commands[:, 0], c["prev_action"][:, 96:])
        prev = b.initial(bs, "cuda")
        if older:
            for old, new in zip(history["carry"], prev):
                for key in old:
                    incoming = old[key][start : start + bs].clone()
                    for i, (_, t) in enumerate(specs[start : start + bs]):
                        if t == 0:
                            incoming[i].zero_()
                    getattr(new, key).copy_(incoming)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            # Change only the carry at the beginning of the 96 real observations.
            # S4D and the episodic store still start empty. Both arms use a null incoming projection at the cut.
            with patch.object(b, "initial", return_value=prev):
                base = R.prefix(m, c, 96, 420000 + 100 * start)
            obs = m.perception(c["frames"][:, :96], c["fixation"][:, :96])
            rs = m.record.scan(obs.p, c["first"][:, :96], m.record.zero(bs, "cuda"))[1]
            x = b.percept_embed(obs, rs)
            alt = c["action"][:, :96].clone()
            alt[:, -1] = commands[:, 1, 0]
            y, h = b(b.tokens(x, c["reward"][:, :96], c["terminated"][:, :96], alt), prev)
            other = R.branch(base)
            other.carry = h
            other.pred = y[:, -1:]
            initial = []
            for root in [base, other]:
                feat = out.features(root.pred, None)
                initial.append(
                    torch.cat(
                        [
                            (layer(feat).float().softmax(-1) * out.bin_value).sum(-1)
                            for layer in [out.reward, *list(out.ahead)]
                        ],
                        dim=-1,
                    )
                )
        trace = []
        for draw in range(draws):
            for plan, root in enumerate([base, other]):
                for empty in [0, 1]:
                    st = R.branch(root)
                    steps = []
                    for t in range(15):
                        cmd = commands[:, plan, t : t + 1]
                        key = 1745672 + start * 10000 + draw * 100 + t * 5
                        u = torch.rand(bs, device="cuda", generator=rng(key), dtype=torch.float64)
                        shift, _ = prior.sample(st.p, st.v, cmd[:, 0], u)
                        pos = st.pos + shift[:, None]
                        placeholder = torch.ones(bs, 1, 2, device="cuda", dtype=torch.long)
                        if empty:
                            st.bank = M.PlaceStream(den.place, bs, torch.device("cuda"))
                        st.bank.read(
                            pos, c["ts"][:, 96 + t : 97 + t], c["episode"][:, 96 + t : 97 + t], placeholder
                        )
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            context = b.memory(st.pred), st.record
                            f = out.features(st.pred, None)
                            g = rng(key + 1)
                            reward = out.sample_reward(f, g)
                            dead = (
                                torch.rand(reward.shape, device="cuda", generator=g)
                                > out.cont_logit(f, reward).sigmoid()
                            )

                            def look(p, v):
                                gen = rng(key + 2)
                                pc, vc = M.context_noise((p, v), E.context / den.k_max, gen)
                                return sample_fixation(
                                    E,
                                    pc,
                                    vc,
                                    cmd,
                                    context,
                                    torch.rand((bs, 1), device="cuda", dtype=torch.float64, generator=gen),
                                    pos,
                                )

                            parts, xy = M.sample(
                                den,
                                [(81, 16), (9, 64), (8,)],
                                cmd,
                                context,
                                placeholder,
                                st.cache,
                                cfg,
                                rng(key + 3),
                                choose=look,
                                place=st.bank,
                                pos=pos,
                            )
                            st.cache = M.context_pass(
                                den,
                                parts,
                                cmd,
                                context,
                                xy,
                                st.cache,
                                cfg,
                                rng(key + 4),
                                place=st.bank,
                                pos=pos,
                            )
                            st.record = m.record.scan(
                                parts[0], torch.zeros_like(cmd, dtype=torch.bool), st.record[:, 0]
                            )[1]
                            embed = b.percept_embed(M.Percept(*parts, xy), st.record)
                            y, st.carry = b(
                                b.tokens(embed, reward, dead, c["action"][:, 96 + t : 97 + t]), st.carry
                            )
                            st.pred = y[:, 1:2]
                            st.pos = pos
                            st.p = parts[0][:, 0]
                            st.v = parts[2][:, 0]
                            val = (out.bin_logp(f).exp() * out.bin_value).sum(-1)
                        steps.append(torch.cat([val, reward, dead.float(), shift], -1))
                    trace.append(torch.stack(steps, 1))
            if draw == 0:
                output(start, "first draw", torch.cuda.max_memory_allocated())
        z = torch.stack(trace, 1).view(bs, draws, 2, 2, 15, 5).cpu().numpy()
        assert np.isfinite(z).all()
        np.testing.assert_array_equal(z[:, :, :, 0, 0], z[:, :, :, 1, 0])
        first = torch.stack(initial, 1).cpu().numpy()
        np.testing.assert_allclose(z[:, 0, :, 0, 0, 0], first[:, :, 0], rtol=1e-6, atol=1e-6)
        save(
            name,
            ep=np.array([e for e, t in specs[start : start + bs]]),
            act=a[start : start + bs],
            ahead=first,
            mean=z[..., 0],
            rew=z[..., 1],
            death=z[..., 2].astype(bool),
            step=z[..., 3:].astype(int),
        )
        output("finished", start + bs)


if __name__ == "__main__":
    run()
