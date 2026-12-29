"""CPU matched draw diagnostic, no alteration of the training code. See FOCUS_PLAN."""

from records import D, np, sys, load
import torch
import gc
from maze_cpu import EX, net, note, prep, prior
from collections import defaultdict

ARMS = ["full", "exact1", "top1", "top8", "top64", "per_token", "per_pass", "round3", "drop3", "none"]


def ent(p):
    return -(p * p.clamp_min(1e-15).log()).sum(-1)


def diagnostics(z, prob, source, frame, ok):
    # All queries of the post-glimpse half, per round.
    z = z[:, 32:]
    p = prob[:, 32:]
    n = p[:, :, 0]
    m = p[:, :, 1:]
    v = m.sum(-1, keepdim=True)
    u = m / v.clamp_min(1e-15)
    best = m.max(-1)
    rank = best.indices
    active = best.values > n
    count = torch.zeros(len(z), 32, int(frame.max()) + 1)
    times = count.scatter_add_(2, frame[:, None].expand_as(m), u)
    # Deduplicate the drawn observations before computing entropy.
    a, order = source.sort(-1)
    index = (a != a.roll(1, 1)).long().cumsum(1) - 1
    idx = torch.zeros_like(index).scatter_(1, order, index.clamp_min(0))
    cells = torch.zeros_like(u).scatter_add_(2, idx[:, None].expand_as(u), u)
    votes = torch.stack([rank, source.gather(1, rank), frame.gather(1, rank)], -1)
    heat = (50 * z).softmax(-1)
    p1 = heat.max(-1).values
    top = m.topk(64).values / v.clamp_min(1e-15)
    metrics = dict(
        top1=top[..., 0],
        mass=best.values,
        null=n,
        null_wins=(~active).float(),
        top8=top[..., :8].sum(-1),
        top64=top.sum(-1),
        drawn_log=ent(u),
        patch_log=ent(cells),
        moment_log=ent(times),
        heat_top=p1,
        heat_diffuse=(p1 < 0.9).float(),
        heat_log=ent(heat),
    )
    return votes, active, best.values, torch.stack([v.mean(-1) for v in metrics.values()], -1), list(metrics)


class Policy:
    def __init__(self, win, w):
        self.mo, self.win, self.w = w.motor, win, w
        self.mem, self.drawn = win.memories(w, 0, True)
        self.k, self.v, bulk = self.mem
        self.mo.remember = lambda *a, **k: self.mem
        self.summary = []
        for j, q in enumerate(self.mo.asks.values()):

            def read(h, there, given, bulk, key, contents, asked=None, mod=q, layer=j):
                # Use exactly the trained bf16 question and keys. Accumulate scores in float.
                z = mod.pose(h, there, given, bulk).to(key.dtype)
                if self.arm == "none" or (self.arm == "round3" and layer != 2) or (self.arm == "drop3" and layer == 2):
                    return mod.back(h.new_zeros(*h.shape[:-1], mod.back.in_features))
                if self.arm == "full":
                    self.keep.append(z)
                    v = torch.nn.functional.scaled_dot_product_attention(z[:, None], key[:, None], contents[:, None], scale=1.0)[
                        :, 0
                    ]
                else:
                    v = self.transform(z)
                return mod.back(v.view(*h.shape[:3], -1))

            q.forward = read

    def free(self):
        del self.mo.remember
        for q in self.mo.asks.values():
            del q.forward

    def transform(self, q):
        chosen = []
        for start in range(0, len(q), 8):
            at = slice(start, start + 8)
            z = q[at].float() @ self.k[at].float().mT
            prob = z.softmax(-1)
            w = prob[:, :, 1:]
            mass = w.sum(-1, keepdim=True)
            v = self.v[at].float()
            if self.arm == "exact1":
                ans = v[torch.arange(len(z))[:, None], z.argmax(-1)]
            elif self.arm.startswith("top"):
                k = int(self.arm[3:])
                s, i = z[:, :, 1:].topk(k)
                val = v[torch.arange(len(z))[:, None, None], i + 1]
                ans = mass * (val * s.softmax(-1)[..., None]).sum(2)
            elif self.arm.startswith("per_"):
                n = 4 if self.arm == "per_token" else 32
                mean = w.reshape(len(z), -1, n, w.size(-1)).mean(-2)
                ans = mean @ v[:, 1:]
                ans = (ans / mean.sum(-1, keepdim=True).clamp_min(1e-15)).repeat_interleave(n, 1) * mass
            else:
                ans = prob @ v
            chosen.append(ans.bfloat16())
        return torch.cat(chosen)

    def analyze(self):
        votes = []
        valid = []
        mass = []
        stats = []
        _, row, cell, ok = self.drawn
        source = row * 81 + cell
        for q in self.keep:
            seen = []
            for i in range(0, len(q), 4):
                sl = slice(i, i + 4)
                z = q[sl].float() @ self.k[sl].float().mT
                v, b, m, g, names = diagnostics(z, z.softmax(-1), source[sl], row[sl], ok[sl])
                seen.append((v, b, m, g))
            v, b, m, g = map(torch.cat, zip(*seen))
            votes.append(v)
            valid.append(b)
            mass.append(m)
            stats.append(g)
        v, b, m = torch.cat(votes, 1), torch.cat(valid, 1), torch.cat(mass, 1)
        totals = []
        for a, c, p in zip(v, b, m):
            totals.append([len(a[m, j].unique()) for m in [torch.ones_like(c), c, c & (p >= 0.10)] for j in range(3)])
        return dict(
            names=names,
            stats=torch.stack(stats, 1).numpy(),
            votes=np.array(totals),
            unique=np.array([len(a[u].unique()) for a, u in zip(source, ok)]),
        )

    def run(self, identity=False):
        self.keep = []
        results = []
        for a in ARMS + (["literal"] if identity else []):
            self.arm = a
            results.append(self.mo(self.w.fields, self.win.store, self.win.seen)[0][0])
        res = torch.stack(results, 1).float()
        if identity:
            note(
                "literal contrast",
                float((res[:, 0] - res[:, -1]).abs().max()),
                float((res[:, 0].argmax(-1) == res[:, -1].argmax(-1)).float().mean()),
            )
            assert (res[:, 0] - res[:, -1]).abs().max() < 0.04
            res = res[:, :-1]
        return res, self.analyze()


@torch.no_grad()
def run(n):
    model, cfg, w = net(2)
    tape = load("maze", 2, "how-motor")["rows"]
    worlds = np.unique(tape[:, 0].astype(int))
    for i in worlds[:n]:
        dest = D / "run" / f"focus_{i}.npz"
        if dest.exists():
            continue
        ev, st, ep = prep(i, model, cfg)
        result = defaultdict(list)
        for a in prior(i)[[2, 6]]:
            win = EX.Window(model, cfg, ev, st, 0, int(a))
            sel = (tape[:, 0] == i) & (tape[:, 1] >= a + 8) & (tape[:, 1] < a + 64)
            assert sel.sum() == 56
            ref = EX.answer(w, win)
            p = Policy(win, w)
            try:
                res, s = p.run(i == worlds[0])
            finally:
                p.free()
            torch.testing.assert_close(res[:, 0], ref, atol=0, rtol=0)
            names = s.pop("names")
            for key, v in s.items():
                result[key].append(v[8:])
            result["scores"].append(res[8:].numpy())
            result["tape"].append(tape[sel])
            note(i, int(a), "baseline", float((res[8:, 0].argmax(1).numpy() == tape[sel, 15]).mean()), s["votes"].mean(0))
            del win, p, res, ref
        np.savez_compressed(dest, **{k: np.concatenate(v) for k, v in result.items()}, arms=ARMS, names=names)
        del st, ev
        gc.collect()
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 48)
