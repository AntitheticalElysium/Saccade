"""A matched motor exam. At each decision the controller has the same causal tape.

A second score uses the full saved teacher probabilities as a variance
control. Those probabilities never enter training. A teacher with the last
64 transitions is used to identify possible pressure for remembering.
"""

from context import (
    torch,
    M,
    TR,
    E,
    D,
    np,
    REVIEW,
    ACTORS,
    EXPANDED,
    DIR,
    save,
    identity,
)
from lessons import controlled
import stage, time, sys
from policy import C

SKIP = 8
LENGTH = 64
KLOOK = 8192


def read(tag, device="cuda"):
    path = DIR / stage.args_valid(tag) / "actors.pt"
    ck = stage.checkpoint(path)
    assert ck["origin"]["code"] == identity()
    assert ck["state"]["frames"] > 25_600_000 and ck["origin"]["turn"] == ck["origin"]["budget"]
    cfg = ck["cfg"]
    assert cfg == stage.config()
    m = M.M0(cfg).to(device).eval().requires_grad_(False)
    m.load_state_dict(ck["model"])
    variants = tuple(ck["actors"])
    assert variants in (ACTORS, EXPANDED)
    heads = C.build(cfg, m.denoiser.place.fields, variants, 1226, device)
    for k, net in heads.items():
        net.load_state_dict(ck["actors"][k])
        net.entries = KLOOK
        net.eval().requires_grad_(False)
    return cfg, m, heads, ck


def columns(eps, i, meta):
    # The foil is the teacher's favourite action after truncation. Its
    # disagreement with the modal action is a diagnostic, not the label.
    teacher, need = E.needs(eps)
    clean = lambda key: np.concatenate([D.episode_fields(e)[key].cpu().numpy() for e in eps])
    action = clean("actions_taken")
    rng = clean("exogenous")
    logits = clean("expert_logits").astype(float)
    assert len(action) == 2520 and np.isfinite(logits).all()
    np.testing.assert_array_equal(action, meta["action"][i])
    np.testing.assert_array_equal(rng, meta["exogenous"][i])
    prob = np.exp(logits - logits.max(-1, keepdims=True))
    prob /= prob.sum(-1, keepdims=True)
    best = meta["full"][i]
    # The monitor has full precision logits. FP16 can only reverse
    # close ties. Ensure the measured tolerance is small.
    delta = logits.max(-1) - logits[np.arange(len(best)), best]
    assert delta.max() < 0.05, (i, delta.max())
    keep = np.concatenate([controlled(e) for e in eps])
    np.testing.assert_array_equal(keep, ~rng & ~meta["sleep"][i])
    t = meta["clock"][i].astype(int)
    assert np.all(np.diff(t) >= 1)
    old = meta["short"][i] < 255
    np.testing.assert_array_equal(need[t], np.where(old, (best == meta["short"][i]).astype(int), 2))
    np.testing.assert_array_equal(teacher[t[old]], best[old])
    n = len(teacher)
    index = np.full(n, -1)
    index[t] = np.arange(len(t))
    return dict(
        index=index,
        keep=keep,
        action=action,
        best=best,
        need=need[t],
        prob=prob,
        delta=delta,
        life=meta["life"][i],
        r=meta["reward"][i],
        surprise=meta["kl"][i],
    )


def tile(c, indices):
    k = c["index"][indices]
    seen = k >= 0
    ix = k.clip(min=0)
    return {key: v[ix] for key, v in c.items() if key != "index"} | dict(keep=seen & c["keep"][ix], t=indices)


def windows(n, i, m):
    assert n >= 4 * LENGTH
    return (
        np.sort(
            np.random.default_rng([3, int(i)]).choice(
                np.arange(3, n // LENGTH), min(m, n // LENGTH - 3), replace=False
            )
        )
        * LENGTH
    )


def predict(agents, m, cfg, life, st, start):
    f = m.denoiser.place.fields
    seen = E.Window(m, cfg, life, st, 0, int(start)).seen
    assert all(not seen.there[key].any() for key in f.NEXT)
    pre = C.Offers(agents["packed"], f, st, seen, torch.Generator(seen.row.device).manual_seed(int(start)))
    choices = []
    for name, net in agents.items():
        key, val, bulk = pre.for_motor(net)
        r = net.decide(f, seen, (key, val, bulk))
        # Remove *direct* actor retrieval over the entire window, leave the
        # world's access in place. Preserve the zero-valued first slot.
        off = net.decide(f, seen, (key[:, :1].contiguous(), val[:, :1].contiguous(), bulk))
        assert not val[:, 0].count_nonzero()
        group = torch.stack([r.logits, r.early, off.logits], dim=-2)
        assert torch.isfinite(group).all()
        choices.append(group[0, SKIP:])
        del key, val, bulk, off, r
    return torch.stack(choices, 1).cpu().numpy()


def audit():
    # No simulator or trained model. Inspect paired opportunities across all
    # teacher tapes, limiting resident video pages by clearing the shard cache.
    cfg = stage.config()
    worlds = E.games(cfg)
    assert len(worlds) == 144
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    reports = {}
    for i, eps in enumerate(worlds):
        q = columns(eps, i, meta)
        w = windows(len(q["index"]), i, 8)
        x = tile(q, (w[:, None] + np.arange(SKIP, LENGTH)).flatten())
        h = x["keep"]
        stay = q["keep"]
        back = x["need"] == 0
        reports[i] = dict(
            e=float(meta["eps"][i]),
            stated=int(stay.sum()),
            labels=int(h.sum()),
            dependence=int((h & back).sum()),
            disagreements=int(((q["action"] != q["best"]) & stay).sum()),
            expected=float(((1 - q["prob"].max(1)) * stay).sum()),
            ties=int((q["prob"].argmax(1) != q["best"]).sum()),
            largest_logit_gap=q["delta"].max(),
        )
        if i % 12 == 11:
            D.shard.cache_clear()
    select = {}
    for n in [12, 24, 48, 72, 144]:
        r = [reports[j] for j in np.linspace(0, 143, n, dtype=int)]
        a = select[str(n)] = {
            k: int(sum(v[k] for v in r)) for k in ("stated", "labels", "dependence", "disagreements", "ties")
        }
        a["expected_disagreements"] = float(sum(v["expected"] for v in r))
        a["largest_logit_gap"] = float(max(v["largest_logit_gap"] for v in r))
        print(n, a, flush=True)
    save("opportunities", dict(samples=select, worlds=reports))
    assert not torch.cuda.is_initialized()


@torch.no_grad()
def grade(tag, n=24, count=8):
    cfg, m, nets, ck = read(tag)
    meta = dict(np.load(REVIEW / "craftax_metadata.npz"))
    worlds = E.games(cfg)
    assert len(worlds) == 144
    ids = np.linspace(0, len(worlds) - 1, n, dtype=int)
    path = DIR / tag / f"panel_{n}_{count}"
    path.mkdir(exist_ok=True)
    wsum = TR.file_sha256(DIR / tag / "actors.pt")
    start = time.monotonic()
    with TR.autocast(torch.device("cuda"), cfg):
        for j, i in enumerate(ids):
            fn = path / f"{i:03d}.npz"
            if fn.exists():
                with np.load(fn) as old:
                    assert str(old["parent"]) == wsum
                continue
            seq = worlds[i]
            col = columns(seq, int(i), meta)
            w, store = E.lived(m, cfg, seq, int(i))
            store.rekey(m.denoiser.place.fields, store.t)
            L = w["c"]["first"].shape[1]
            assert L == len(col["index"])
            offsets = windows(L, int(i), count)
            score = np.concatenate([predict(nets, m, cfg, w, store, int(a)) for a in offsets])
            tests = tile(col, (offsets[:, None] + np.arange(SKIP, LENGTH)).flatten())
            assert score.shape == (len(tests["t"]), len(nets), 3, 17)
            assert not np.any(tests["keep"] & (tests["action"] >= 17))
            with fn.with_suffix(".tmp").open("wb") as g:
                np.savez_compressed(g, **tests, agent=score, arms=list(nets), world=int(i), parent=wsum)
            fn.with_suffix(".tmp").replace(fn)
            del w, store
            print(
                "world",
                j + 1,
                "of",
                len(ids),
                int(i),
                int(tests["keep"].sum()),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    print("done", wsum, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        audit()
    else:
        TR.pin_kernels()
        torch.cuda.set_per_process_memory_fraction(0.84)
        grade(sys.argv[1], *map(int, sys.argv[2:]))
