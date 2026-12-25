"""Do the fitted value projections make an earlier observed change recoverable, even granting the exact source?"""

from extra import get, Path, torch, learn, standard, F, np, json, estimates, ROOT, RUN
import sys

DATA = Path.home() / ".cache/saccade_runs/20261218_request_context/data"
C = 81 * 16
OBS = C + 9 * 64 + 49 + 8


def observation(z):
    parts = []
    rest = []
    for g in np.unique(z["world"] // 24):
        i = z["world"] // 24 == g
        meta = np.load(DATA / f"meta{g}.npz")
        w = z["world"][i] % 24
        t = z["time"][i]
        a = w[:, None], t[:, None] + np.arange(2)
        read = lambda name: torch.tensor(np.load(DATA / f"{g}_{name}.npy", mmap_mode="r")[a])
        fix = read("fix").long()
        ids = (fix[..., 0] - 1) * 7 + fix[..., 1] - 1
        assert ids.min() >= 0 and ids.max() < 49
        goal = torch.cat(
            [read("p").flatten(2), read("g").flatten(2), F.one_hot(ids, 49), read("v")], -1
        ).float()
        assert np.allclose(goal[:, 1, :C].numpy(), z["response"][i])
        action = F.one_hot(torch.tensor(meta["act"][w, t]).long(), 17)
        r = torch.tensor(meta["reward"][w, t + 1]).float()
        d = torch.tensor(meta["done"][w, t + 1])
        extra = torch.cat([action, (r.sign() * r.abs().log1p())[:, None], d[:, None]], -1)
        parts.append(goal)
        rest.append(extra)
    return torch.cat(parts), torch.cat(rest)


def reps(arm, z, pair, rest):
    ck = torch.load(RUN / f"fit_{arm}.pt", map_location="cpu", weights_only=False, mmap=True)
    assert ck["next"] == 9
    for tag, w in [
        ("belief", {k[12:]: v for k, v in ck["weights"].items() if k.startswith("belief.read.")}),
        ("eye", {k[5:]: v for k, v in ck["eye"].items() if k.startswith("read.")}),
    ]:
        W = w["v.weight"].float()
        full = F.linear(torch.cat([pair.flatten(1), rest], 1).bfloat16().float(), W, w["v.bias"].float())
        yield tag + "_V", full
        yield tag + "_out", F.linear(full, w["out.weight"].float())
        # Diagnostic subtraction. Bind the same channel of the two peripheries. No gaze, action, or label-specific indexes.
        U = W[:, OBS : OBS + C]
        x = pair[:, 0, :C]
        y = pair[:, 1, :C]
        dif = F.linear(y - x, U)
        yield tag + "_same_change", dif
        yield tag + "_same_all", full - F.linear(x, W[:, :C] + U)
        yield tag + "_same_innovation", F.linear(y - torch.tensor(z["forecast"]).float(), U)
        yield tag + "_same_hybrid", torch.cat([full[:, ::2], dif[:, 1::2]], 1)


def audit(arm, z, pair, rest):
    y = np.diff(z["truth"], axis=1)[:, 0]
    hold = z["world"] >= 216
    out = {}
    for tag, x in reps(arm, z, pair, rest):
        pred = np.zeros((len(y), 2), int)
        for event in ["drink", "cow", "plant"]:
            kind = z["tag"] == event
            train = np.where(kind & ~hold)[0]
            test = np.where(kind & hold)[0]
            X = standard(x.numpy(), hold | ~kind)
            for i in range(2):
                pred[test, i] = learn(X, y, train, test, 1812 + i)
        out[tag] = pred[hold]
        print(arm, tag, x.shape[-1], round(float((out[tag] == y[hold, None]).mean()), 4), flush=True)
    correct = {k: (v == y[hold, None]).mean(1) for k, v in out.items()}
    for tag in ["belief", "eye"]:
        for item in ["same_hybrid", "same_change", "same_innovation", "same_all"]:
            correct[tag + "_uplift_" + item] = correct[tag + "_" + item] - correct[tag + "_V"]
    result = estimates(z["world"][hold], correct)
    (ROOT / f"values_{arm}.json").write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(ROOT / f"values_{arm}.npz", world=z["world"][hold], y=y[hold], **out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    z = get()[0]
    pair, rest = observation(z)
    for arm in sys.argv[1:]:
        audit(arm, z, pair, rest)
