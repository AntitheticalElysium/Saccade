"""Paired tests of generalization. No fitting, label selection or gradients."""

from .core import torch, np, cat, log, load, save, write, se, SEEDS, RUN
from .stress import TYPES, N, T
from . import match, episodes, learn, relate
import torch.nn.functional as F


def get():
    records = []
    for i in range(0, N, 4):
        x = load(f"factor_{i:04d}")
        x.pop("images")
        records.append(x)
    return cat(records)


@torch.no_grad()
def run():
    d = get()
    v = cat([load(f"factor_stim_{i:04d}") for i in range(0, N, 4)])
    n = len(d["ep"])
    i = np.arange(n)
    assert np.all(v["t"] == T)
    np.testing.assert_array_equal(d["ep"], d["ep"][i ^ 2])
    np.testing.assert_array_equal(d["group"], d["group"][i ^ 1])
    np.testing.assert_allclose(v["p"][d["ok"]], v["p"][(i ^ 2)[d["ok"]]], atol=0.005)
    rt = d["raw"] * (d["death"].cumsum(-1) - d["death"] == 0)
    y = (rt * 0.997 ** np.arange(5)).sum(-1).mean(2)
    obs = {k: torch.tensor(z) for k, z in v.items()}
    tab = dict(
        e=d["ep"], y=y, t=v["t"], flip=i ^ 1, opposite=i ^ 2, ok=d["ok"], a=d["plans"].astype(int), b=i
    )
    base = {k: torch.tensor(z) for k, z in tab.items()}
    prior = dict(sensory=v["sensory"], command=d["past"].astype(int), pay=d["pay"])
    bank = dict(
        x=obs["event"], a=torch.tensor(d["past"]), r=torch.tensor(d["pay"]), move=torch.tensor(d["move"])
    )
    output = {}
    for s, seed in zip(SEEDS, episodes.SEEDS):
        p = episodes.sweep.rebuild("store:forecast_detach", seed, "p", "cpu")
        f = relate.binding(s, False)
        hidden = []
        hook = p.score.register_forward_pre_hook(lambda _m, x: hidden.append(x[0]))
        h = []
        k = []
        u = []
        for j in torch.arange(n).split(128):
            r = p(obs, j, base["a"][j], detail=True)
            h.append(torch.stack(hidden, 2).half())
            hidden.clear()
            alpha = r[-1]
            spatial = F.normalize(f.k(obs["store"][j].float()), dim=-1) * (obs["old_time"][j] >= 0)[..., None]
            z = (alpha.flatten(1, 3) @ spatial).view(*alpha.shape[:-1], -1)
            k.append(z.half())
            u.append(r[1])
        hook.remove()
        a = {**base, "x": torch.cat(h), "raw": torch.cat(u)}

        def add(key, res):
            output.setdefault(key, []).append(res)

        add("frozen", (a["raw"] * 0.997 ** torch.arange(5)).sum(-1).numpy())
        for mode in ["recall", "self"]:
            m = episodes.Query(mode)
            m.load_state_dict(
                torch.load(RUN / f"adjusted_{mode}_{seed}.pt", weights_only=True, map_location="cpu")["state"]
            )
            add(mode, episodes.test(m, (a, bank))[0].numpy())
        q = dict(learned=torch.cat(k).numpy(), score=a["raw"].numpy())
        assert (RUN / f"matching_{s}_learned.pt").exists()
        model = match.fit(base, None, s, "learned")
        for cond in ["intact", "no_reward", "exchange", "switch", "omit", "upper", "lower", "unrelated"]:
            before = prior
            tag = cond
            if cond in ("upper", "lower", "unrelated"):
                x = prior["sensory"].copy()
                if cond == "upper":
                    x[:, 0, :63] = x[i ^ 2, 0, :63]
                if cond == "lower":
                    x[:, 0, 63:] = x[i ^ 2, 0, 63:]
                if cond == "unrelated":
                    x[:, 9] = x[i ^ 2, 9]
                before = {**prior, "sensory": x}
                tag = "intact"
            features = match.pack(before, q, tab["t"], i, i ^ 2, s, "learned", tag, i)
            add(cond, match.predict(model, base, features, torch.arange(n))[0].numpy())
        log(seed)
    out = {k: np.stack(z) for k, z in output.items()}
    save("generalization", **tab, mode=d["group"], **out)
    results = {}
    good = (np.ptp(y, axis=1) > 0.2) & d["ok"]
    target = y.argmax(1)
    decisive = (
        good
        & good[i ^ 1]
        & good[i ^ 2]
        & good[i ^ 3]
        & (target != target[i ^ 1])
        & (target != target[i ^ 2])
        & (target == target[i ^ 3])
    )
    for j, g in enumerate(TYPES):
        use = d["ok"] & (d["group"] == j)
        z = learn.summarize({**tab, "ok": use}, out, T)
        results[g] = z
        log(g, {k: round(v["correct"]["mean"], 4) for k, v in z.items()})
    comparisons = {}
    for m in ["intact", "recall", "frozen", "no_reward"]:
        v = (out[m].argmax(-1) == target).mean(0)
        for j1, j2 in [(1, 0), (2, 1), (3, 1), (4, 2)]:
            k = np.flatnonzero(d["group"] == j1)
            other = k + (j2 - j1) * 4
            np.testing.assert_array_equal(d["ep"][k], d["ep"][other])
            comparisons[m + "_" + TYPES[j1] + "_vs_" + TYPES[j2]] = se(
                d["ep"][k], v[k], decisive[k] & decisive[other], v[other]
            )
    for j, g in enumerate(TYPES):
        v = (out["intact"].argmax(-1) == target).mean(0)
        for cond in [
            "recall",
            "frozen",
            "upper",
            "lower",
            "switch",
            "no_reward",
            "unrelated",
            "exchange",
            "omit",
        ]:
            comparisons[g + "_vs_" + cond] = se(
                d["ep"], v, (d["group"] == j) & decisive, (out[cond].argmax(-1) == target).mean(0)
            )
    write("crossing", dict(conditions=results, paired=comparisons))


if __name__ == "__main__":
    run()
