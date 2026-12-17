"""Which of two equally plausible sensor continuations is consistent with the earlier events?"""

from .core import np, torch, time, sys, load, save, write, log, guard, SEEDS, RUN, se
from torch import nn
import torch.nn.functional as F
from copy import deepcopy


def collect(role):
    rows = load("rule_" + role)["rows"]
    out = []
    for i, row in enumerate(rows):
        q = load(f"experience_{role}_{i:04}")
        np.testing.assert_array_equal(q["rows"], row)
        assert q["cue"].shape[1] == int(row[1]) + 2
        assert np.array_equal(q["cue"][0, -10:-1], q["cue"][1, -10:-1])
        out.append(q)
    return rows, out


def decision(e, v):
    # v: score differential (candidate 1 minus candidate 0), shape [game,history=2].
    hit = (1 + np.sign(v) * np.array([-1, 1])) / 2
    return dict(
        hit=se(e, hit.mean(1)),
        both=se(e, (hit == 1).all(1).astype(float)),
        effect=se(e, v[:, 1], reference=v[:, 0]),
    )


def readout(tr, te, train, valid, e):
    from scipy.linalg import solve

    # One history at a time. Explicit rule labels only for this auxiliary decoder.
    def pred(q, key):
        if key == "avg":
            return q["cue"][:, :-1].astype("f").mean(1)
        if key == "last":
            return q["cue"][:, -2].astype("f")
        if key == "delta":
            seq = q["cue"][:, :-1].astype("f")
            return np.abs(np.diff(seq, axis=1)).mean(1)
        return q[key]

    results = {}
    for key in ("state", "prior", "recent", "projection", "archive", "avg", "delta", "last"):

        def features(seq):
            return np.stack([pred(x, key) for x in seq]).reshape(len(seq) * 2, -1).astype("f")

        b = features(tr)
        x = features(te)
        fit = (train[:, None] * 2 + np.arange(2)).flatten()
        val = (valid[:, None] * 2 + np.arange(2)).flatten()
        mu = b[fit].mean(0)
        sd = b[fit].std(0).clip(1.0e-3)

        def norm(a):
            return (a - mu) / sd / b.shape[1] ** 0.5

        z = norm(b[fit])
        y = np.tile([-1.0, 1.0], len(fit) // 2)
        g = (z @ z.T).astype(float)
        a = norm(b[val]) @ z.T
        options = []
        for lam in (1.0, 0.1, 0.01, 0.001, 0.0001):
            w = solve(g + lam * np.eye(len(y)), y, assume_a="pos")
            risk = np.mean((a @ w - np.tile([-1.0, 1.0], len(val) // 2)) ** 2)
            options.append((risk, lam, w))
        loss, pen, w = min(options, key=lambda r: r[0])
        raw = (norm(x) @ z.T @ w).reshape(-1, 2)
        results[key] = dict(**decision(e, raw), penalty=pen, loss=loss)
        save("diagnostic_" + key, x=raw, e=e)
        log(key, results[key]["hit"]["mean"], results[key]["both"]["mean"])
    write("rule_probe", results)


def pack(items, index, device):
    # The input ends at t. Column t+1 is a downstream answer candidate only.
    batch = [items[i] for i in index]
    n = len(batch)
    lengths = np.array([q["cue"].shape[1] - 2 for q in batch])
    length = max(lengths)
    p = np.zeros((n, 2, length, 81, 16), dtype="f2")
    a = np.zeros((n, 2, length), dtype="i8")
    prev = p.copy()
    current = []
    commands = []
    candidates = []
    for i, (example, t) in enumerate(zip(batch, lengths)):
        p[i, :, :t] = example["cue"][:, :t]
        prev[i, :, :t] = example["cue"][:, 1 : t + 1]
        a[i, :, :t] = example["command"][:, :t]
        current.append(example["cue"][:, t])
        candidates.append(example["cue"][:, t + 1])
        commands.append(example["command"][:, t])
    return [
        torch.as_tensor(x, device=device)
        for x in (p, prev, a, np.stack(current), np.stack(commands), np.stack(candidates), lengths)
    ]


class Response(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.command = nn.Embedding(17, 8)
        self.match = nn.Sequential(nn.Linear(40, 24), nn.SiLU(), nn.Linear(24, 32))
        self.q = nn.Sequential(nn.Linear(24, 24), nn.SiLU(), nn.Linear(24, 16))
        self.null = nn.Linear(16, 1)
        self.score = nn.Sequential(nn.Linear(56, 48), nn.SiLU(), nn.Linear(48, 1))

    def forward(self, obs, post, commands, now, cmd, answer, lengths, condition="intact"):
        # Shared computation for all slots, with no location, item labels, step of earlier evidence or direction of rule change.
        B, _, L, W, C = obs.shape
        t = torch.arange(L, device=obs.device)[None]
        valid = t < lengths[:, None]
        if condition == "eight":
            valid = valid & (t >= lengths[:, None] - 8)
        if condition == "swap_memory":
            obs = obs.flip(1)
            post = post.flip(1)
        if condition == "scramble":
            j = (lengths[:, None] - 1 - t).clamp_min(0)
            commands = commands.gather(2, j[:, None].expand_as(commands))
        if condition == "swap_response":
            post = post.flip(1)
        if condition == "shuffle_post":
            j = (t + 1) % lengths[:, None]
            post = post.gather(2, j[:, None, :, None, None].expand_as(post))
        if self.mode == "actionless":
            commands = commands * 0
            cmd = cmd * 0
        code = self.command(commands).unsqueeze(-2).expand(-1, -1, -1, W, -1)
        key, val = self.match(torch.cat([obs.float(), post.float(), code], 4)).chunk(2, dim=-1)
        current = torch.cat([now.float(), self.command(cmd)[:, :, None, :].expand(-1, -1, W, -1)], -1)
        query = self.q(current)
        raw = (query[:, :, None] * key).sum(-1) / 4.0
        null = self.null(query).transpose(2, 3)
        if self.mode == "mean":
            raw = raw * 0
            null = null * 0
        p = torch.cat([raw.masked_fill(~valid[:, None, :, None], -torch.inf), null], 2).softmax(2)[:, :, :L]
        retrieved = (p[..., None] * val).sum(2)
        context = torch.cat([current, retrieved], -1)
        z = self.score(
            torch.cat(
                [
                    context[:, :, None].expand(-1, -1, 2, -1, -1),
                    answer.float()[:, None].expand(-1, 2, -1, -1, -1),
                ],
                -1,
            )
        ).squeeze(-1)
        return z.sum(3), p


def fit(seq, train, valid, mode, s, dev):
    path = RUN / f"regime_{mode}_{s}.pt"
    torch.manual_seed(s)
    m = Response(mode).to(dev)
    if path.exists():
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["weights"])
        return m.eval()
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.005)
    tic = time.monotonic()
    best = np.inf
    hist = []

    def obj(z):
        return F.cross_entropy(z.flatten(0, 1), torch.arange(2, device=dev).repeat(len(z)))

    for k in range(30):
        m.train()
        terms = []
        ix = np.random.default_rng(s + k).permutation(train)
        for j in range(0, len(ix), 4):
            x = pack(seq, ix[j : j + 4], dev)
            opt.zero_grad(set_to_none=True)
            loss = obj(m(*x)[0])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            terms.append(loss.detach())
        with torch.no_grad():
            m.eval()
            pred = torch.cat([m(*pack(seq, valid[j : j + 4], dev))[0] for j in range(0, len(valid), 4)])
            ev = float(obj(pred))
            hist.append(
                [
                    k,
                    float(torch.stack(terms).mean()),
                    ev,
                    float((pred.argmax(2) == torch.arange(2, device=dev)).float().mean()),
                ]
            )
            if ev < best:
                best = ev
                at = k
                winner = deepcopy(m.state_dict())
        if k - at >= 5:
            break
        if k in (0, 9, 19):
            log(mode, s, hist[-1], round(time.monotonic() - tic, 1))
    torch.save(dict(weights=winner, history=hist, at=at), path)
    m.load_state_dict(winner)
    log("fit", mode, s, hist[at], round(time.monotonic() - tic, 1))
    return m.eval()


@torch.no_grad()
def evaluate(models, rows, seq, dev, mode):
    e = rows[:, 0]
    outputs = {}
    for condition in ["intact", "eight", "swap_memory", "scramble", "swap_response", "shuffle_post"]:
        trials = []
        for j, x in enumerate(seq):
            batch = pack(seq, [j], dev)
            states = []
            for m in models:
                val, w = m(*batch, condition=condition)
                if condition == "intact":
                    swap = m(*batch[:5], batch[5].flip(1), batch[6])[0]
                    torch.testing.assert_close(swap.flip(2), val, rtol=1.0e-6, atol=1.0e-5)
                states.append(val[0].cpu().numpy())
            trials.append(np.stack(states))
        outputs[condition] = np.stack(trials)
    save("law_choice_" + mode, e=e, **outputs)
    stats = {}
    for k, p in outputs.items():
        gap = p[:, :, :, 1] - p[:, :, :, 0]
        score = decision(e, gap.mean(1))
        score["individuals"] = [decision(e, gap[:, i])["hit"]["mean"] for i in range(gap.shape[1])]
        stats[k] = score
    write("probe_" + mode, stats)
    log(mode, [(k, q["hit"]["mean"], q["both"]["mean"]) for k, q in stats.items()])


def main():
    guard()
    tab, tr = collect("train")
    rows, te = collect("dev")
    ids = np.random.default_rng(18372).permutation(len(tab))
    train, valid = ids[:-36], ids[-36:]
    if "--linear" in sys.argv:
        readout(tr, te, train, valid, rows[:, 0])
        return
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.33)
    for mode in ("read", "mean", "actionless"):
        models = [fit(tr, train, valid, mode, s, dev) for s in SEEDS]
        evaluate(models, rows, te, dev, mode)


if __name__ == "__main__":
    main()
