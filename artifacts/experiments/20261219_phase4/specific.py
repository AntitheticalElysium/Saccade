"""Inspect specific memory use separately from a constant shift in the added branch. No further fitting."""

import sys

sys.argv.append("--cpu")
from query import Tape, Ask, SEEDS, ROOT, RUN, torch, array, np, json
from grade import estimates


@torch.no_grad()
def run():
    state = lambda seed: torch.load(RUN / f"model_{seed}_1.pt", weights_only=True, map_location="cpu")
    stats = state(SEEDS[0])["stats"]
    val = Tape("valid", stats)
    test = Tape("dev", stats)
    pol = np.load(ROOT / "policies.npz")
    ep, t, reg, _, _, _, done, changed, dark, _ = test.rows.T
    data = {}
    res = []
    for seed in SEEDS:
        net = Ask(True)
        net.load_state_dict(state(seed)["state"])
        values = []
        capture = net.send.register_forward_hook(lambda m, i, y: values.append(y))
        for j in torch.arange(len(val.rows)).split(64):
            net(val.rows_for(j), val.history(j))
        capture.remove()
        mean = torch.cat(values).mean(0)
        answer = []
        cal = []
        modes = [[], []]
        for j in torch.arange(len(test.rows)).split(64):
            x = test.rows_for(j)
            hist = test.history(j)
            capture = net.send.register_forward_hook(lambda m, i, y: answer.append(y))
            y = net(x, hist)
            capture.remove()
            cal.append(y - y.mean(1, keepdim=True))
            modes[0].append((y.sum(2) / 0.125).softmax(1))
            capture = net.send.register_forward_hook(lambda m, i, y: mean.expand_as(y))
            y = net(x, hist)
            capture.remove()
            modes[1].append((y.sum(2) / 0.125).softmax(1))
        answer = torch.cat(answer)
        y = torch.cat(cal)
        q = torch.cat(modes[0]).numpy()
        np.testing.assert_allclose(q, pol["on" + str(seed)], atol=2e-6)
        d = q.astype(float) - torch.cat(modes[1]).numpy().astype(float)
        diff = q - pol["wrong" + str(seed)]
        use = (reg & 1) != 0
        info = dict(
            null=(1 - pol["weight" + str(seed)].mean(0)).tolist(),
            changed_content_tv=float(abs(diff[use]).sum(1).mean() / 2),
            constant_tv=float(abs(d[use]).sum(1).mean() / 2),
            calibration=((y * test.y).sum((0, 1)) / y.square().sum((0, 1))).tolist(),
            constant_fraction=float(1 - ((answer - mean) ** 2).sum() / answer.square().sum()),
        )
        res.append(d)
        data[seed] = info
        print(seed, info)
    avg = np.mean(res, axis=0)
    for name, values, mask in [
        ("visual", (array("dev", "visual") + array("dev", "second")) / 2, use),
        ("joint", array("dev", "multi")[:, :, 0], use),
        ("changed", array("dev", "outcome"), (done == 0) & (changed > 0)),
        ("death", array("dev", "continuation"), done > 0),
    ]:
        data[name] = estimates(ep[mask], {"over_constant": (avg[mask] * values[mask]).sum(-1)})
        print(name, data[name])
    (ROOT / "specific.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    run()
