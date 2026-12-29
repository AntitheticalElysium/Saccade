"""Would Mamba gain from asking again, once it has heard the answer? (PLAN.md.) On the processor; the agent is frozen; Codex's replay of held-out worlds (20261227_ap1_shared/forecast.py, 20261226_memory_review) is used as it is.

    CUDA_VISIBLE_DEVICES= python rounds.py extract OUT_FOLDER WORLD [WORLD ...]          # what the readers need of each held-out world
    CUDA_VISIBLE_DEVICES= python rounds.py fit OUT_FOLDER READER SEED                    # READER: follow-up, deaf or none
    CUDA_VISIBLE_DEVICES= python rounds.py table OUT_FOLDER
"""
import gc, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED, REVIEW = HERE.parent / "20261227_ap1_shared", HERE.parent / "20261226_memory_review"
PREFIX, BLOCK, HEADS, READ, HIDDEN = 8, 64, 4, 64, 96                    # rows before a world's first; Mamba asks what is older than its stretch; its own numbers (m0.yaml, memory.asking.mamba)
PAIRS = np.random.default_rng(1227).permutation(72)                      # Codex's pairs (a world and its partner): 42 to fit, 6 to stop, 24 to read
FIT, STOP, TEST = (np.sort(np.r_[p, p + 72]) for p in (PAIRS[:42], PAIRS[42:48], PAIRS[48:]))


def extract(out, *worlds):
    sys.path.insert(0, str(SHARED))
    import forecast
    p, X = forecast.setup("new", 10)
    torch = p.torch
    model, cfg = p.load()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    b, a = model.belief, model.belief.recollection
    f = a.fields[0]
    for i in map(int, worlds):
        with torch.no_grad():
            tic, ev = time.time(), p.encode(model, cfg, i)
            c, first = ev["c"], ev["c"]["first"]
            ev["seq"] = first.long().cumsum(1).repeat_interleave(2, 1)
            ev["mid"] = X.stacked(b, ev, b.tokens(ev["e"], c["reward"], c["terminated"], c["action"]), 0, 3)
            lived, _, st = p.TRAIN.live(model, cfg, c, ev["pe"], ev["e"], None, gen=None)
            past, whole = a.past(st), f.whole(*st.split(f, slice(0, st.t)))
            heard = X.stacked(b, ev, X.newask(b, ev, dict(key=past.key, values=past.what), "own"), 3, 5)      # the stream before the sixth layer, with the first answers
            deaf = X.stacked(b, ev, X.newask(b, ev, None, "none"), 3, 5)                                       # ... and with silence in their place
            y = b.final_norm(X.stacked(b, ev, heard, 5, 6))
            before = torch.cat([torch.zeros_like(y[:, :1]), y[:, 1::2][:, :-1]], 1) * (~first)[..., None]
            off = np.abs(p.metric(model, ev, before) - p.metric(model, ev, lived)).mean()
            assert off < 1e-4, off                                       # the same forecasts as when the world was lived
            r = c["reward"][0]
            half = lambda x: x.float().numpy().astype(np.float16)
            keep(out, i, heard=half(heard[0, ::2]), deaf=half(deaf[0, ::2]), before=half(before[0]), key=half(past.key[0]), whole=half(whole[0]), first=first[0].numpy(),
                     base=model.outcome.bin_logp(model.outcome.features(before[0], None)).float().numpy(), bin=model.outcome.bin_of(r).numpy(), there=f.there()[-a.question.P:].numpy())
        print(f"world {i}: {time.time() - tic:.0f} s, replay off by {off:.1e}", flush=True)
        del ev, st, past, whole, heard, deaf, y
        gc.collect()


def keep(out, i, **what):
    """One file per field, so that readers trained side by side share one copy in memory."""
    for k, v in what.items():
        np.save(Path(out) / f"world-{i:03d}-{k}.npy", v)


class World:
    def __init__(self, folder, i, kind):
        import torch
        of = lambda k: torch.from_numpy(np.load(Path(folder) / f"world-{i:03d}-{k}.npy", mmap_mode="c"))
        self.asks = None if kind == "none" else of("heard" if kind == "follow-up" else "deaf")      # what its questions are formed from
        self.key, self.whole = (None, None) if kind == "none" else (of(k) for k in ("key", "whole"))
        self.before, self.base, self.wide = of("before"), of("base"), of("whole").shape[1]
        self.bin, self.there = of("bin").long(), of("there")
        self.when = torch.nonzero(~of("first"))[:, 0]            # the frames whose reward is foreseen, from the belief before them; who asks: the frame before


def reader(kind, wide, bins, there):
    import torch, torch.nn as nn, torch.nn.functional as F
    sys.path.insert(0, str(SHARED / "arm" / "craftax"))
    from saccade import asking as AS

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.question = AS.Question(256, [8] * len(there), HEADS, dict(lean=1., sharp=(4, 32), fresh=(.03, 3)))      # as Mamba's own first round begins
            self.view, self.norm = nn.Linear(wide, READ), nn.RMSNorm(256)
            self.net = nn.Sequential(nn.Linear(256 + HEADS * (READ + 2), HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, bins))
            nn.init.zeros_(self.net[-1].weight), nn.init.zeros_(self.net[-1].bias)

        def forward(self, w, at, memory=None):
            """The log chances of each reward at frames `at` of world w; memory: whose moments are asked (its own)."""
            m, who = memory or w, at - 1
            told = w.base.new_zeros(len(at), HEADS * (READ + 2))
            if kind != "none":
                y, count, fresh, none = (z.squeeze(1) for z in self.question(w.asks[who][:, None].float(), there))
                rows = torch.arange(len(m.key))
                ok = (rows >= PREFIX) & (rows < PREFIX + who[:, None] // BLOCK * BLOCK)                                 # [N, R]
                age = (who[:, None] + PREFIX - rows).clamp(min=1).float().log()
                newest = torch.where(ok, age, torch.inf).amin(-1, keepdim=True).nan_to_num(posinf=0.)
                z = torch.einsum("nhd,rd->nhr", y * count[..., self.question.part], m.key.float()) - fresh[..., None] * (age - newest)[:, None]
                q = torch.cat([none[..., None], z.masked_fill(~ok[:, None], -torch.inf)], -1).softmax(-1)[..., 1:]
                told = torch.cat([q @ self.view(m.whole.float()), q.sum(-1, keepdim=True), (q * age[:, None]).sum(-1, keepdim=True) / 8], -1).flatten(1)
            return (w.base[at] + self.net(torch.cat([self.norm(w.before[at].float()), told], -1))).log_softmax(-1)
    return Reader()


def fit(folder, kind, seed, steps=1500):
    import torch
    torch.set_num_threads(1)
    tic, groups = time.time(), [[World(folder, i, kind) for i in g] for g in (FIT, STOP)]
    train, stop = groups
    torch.manual_seed(int(seed))
    net = reader(kind, train[0].wide, train[0].base.shape[1], train[0].there)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    zero = train[0].bin.mode().values
    rng, best = torch.Generator().manual_seed(int(seed)), (np.inf, None, 0)
    loss_on = lambda ws: float(np.mean([-net(w, w.when).gather(1, w.bin[w.when][:, None]).mean().item() for w in ws]))
    for step in range(steps + 1):
        if step % 75 == 0:
            with torch.no_grad():
                now = loss_on(stop)
            if now < best[0]:
                best = now, {k: v.clone() for k, v in net.state_dict().items()}, step
            if step % 300 == 0:
                print(f"{kind} {seed}: step {step}, stopping worlds {now:.5f} ({time.time() - tic:.0f} s)", flush=True)
        loss = 0.
        for w in (train[int(k)] for k in torch.randint(len(train), (3,), generator=rng)):       # half of the samples where something came, each counting for what it is worth
            some = w.bin[w.when] != zero
            for on in (some, ~some):
                at = w.when[on]
                at = at[torch.randint(len(at), (128,), generator=rng)]
                loss = loss - net(w, at).gather(1, w.bin[at][:, None]).mean() * on.float().mean() / 3
        opt.zero_grad(), loss.backward(), opt.step()
    net.load_state_dict(best[1])
    del train, groups
    test = [World(folder, i, kind) for i in TEST]
    with torch.no_grad():
        score = lambda w, m=None: -net(w, w.when, m).gather(1, w.bin[w.when][:, None])[:, 0].numpy()
        half = len(TEST) // 2                                            # (a world's partner is half the list away)
        np.savez(Path(folder) / f"read-{kind}-{seed}.npz", worlds=TEST, base=np.stack([-w.base[w.when].gather(1, w.bin[w.when][:, None])[:, 0].numpy() for w in test]), own=np.stack([score(w) for w in test]),
                 other=np.stack([score(w, test[(j + half) % len(test)]) for j, w in enumerate(test)]), stopped=best[2])
    print(f"{kind} {seed}: stopped at step {best[2]}, {time.time() - tic:.0f} s", flush=True)


def table(folder):
    sys.path.insert(0, str(REVIEW))
    from forecast_metrics import groupset
    got = {k: [np.load(p) for p in sorted(Path(folder).glob(f"read-{k}-*.npz"))] for k in ("follow-up", "deaf", "none")}
    base = got["none"][0]["base"]
    mean = {k: np.mean([z["own"] for z in v], 0) for k, v in got.items()}
    mean["other"] = np.mean([z["other"] for z in got["follow-up"]], 0)
    half = len(TEST) // 2
    draw = np.random.default_rng(0).integers(half, size=(4000, half))
    print(f"{len(TEST)} worlds, {len(got['deaf'])} readers of each kind (their losses averaged); stopped at steps " + ", ".join(f"{k}: {[int(z['stopped']) for z in v]}" for k, v in got.items()))
    print("Loss on the next reward, in thousandths of a nat: the agent as it is; then what each reader gains on it (more is better); then what the follow-up gains on the deaf one, and with another world's memory\n")
    for g, name in (("late", "late in a world"), ("late_awake", "  awake"), ("late_asleep", "  asleep"), ("late_hit", "  hits"), ("late_uncapped", "  health regained"), ("wake_paid_late", "  wakings that pay"), ("late_positive", "  any gain"), ("early", "early in a world")):
        on = groupset[g][TEST]
        n = on.sum(1)
        pair = lambda v: ((v * on).sum(1)[:half] + (v * on).sum(1)[half:], n[:half] + n[half:])
        def say(v):
            s, k = pair(v)
            return "{:+6.2f} [{:+.2f}, {:+.2f}]".format(1e3 * s.sum() / k.sum(), *(1e3 * np.percentile(s[draw].sum(1) / np.maximum(k[draw].sum(1), 1), [2.5, 97.5])))
        s, k = pair(base)
        print(f"{name:20s}{1e3 * s.sum() / k.sum():8.1f}   no memory {say(base - mean['none'])}   deaf {say(base - mean['deaf'])}   follow-up {say(base - mean['follow-up'])}   | follow-up over deaf {say(mean['deaf'] - mean['follow-up'])}   | own over another's {say(mean['other'] - mean['follow-up'])}")
    late = groupset["late"][TEST]
    print("\nEach pair of readers alone, follow-up over deaf, late:", [round(1e3 * float(((a["own"] - b["own"]) * late).sum() / late.sum()), 2) for a, b in zip(got["deaf"], got["follow-up"])])


if __name__ == "__main__":
    {"extract": extract, "fit": fit, "table": table}[sys.argv[1]](*sys.argv[2:])
