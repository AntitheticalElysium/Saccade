"""Diagnostic of the ability to decline a visual correspondence, trained on within-life sensor displacements."""

from reloc import *


class Open(Match):
    def __init__(self):
        super().__init__()
        self.null = nn.Parameter(torch.tensor(0.5))

    def forward(self, a, b):
        x = super().forward(a, b)
        return torch.cat([x, self.null.expand(len(a), 1) * self.alpha.exp()], 1)


def fit(d):
    torch.manual_seed(1445)
    net = Open()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for i in range(6):
        for ids in torch.randperm(len(d[2])).split(128):
            j = (ids + len(d[2]) // 2) % len(d[2])
            assert (d[-1][ids] != d[-1][j]).all()
            y = net(torch.cat([d[0][ids]] * 2), torch.cat([d[1][ids], d[1][j]]))
            lab = torch.cat([d[2][ids], torch.full_like(ids, len(MOVES))])
            loss = F.cross_entropy(y, lab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print("trained", i, float(net.null.detach()), flush=True)
    return net.eval()


@torch.no_grad()
def measure(model, d, truth=None):
    a, b, lab, world = d
    score = (
        lambda a, b: torch.cat([model(x, y) for x, y in zip(a.split(256), b.split(256))]).softmax(-1).numpy()
    )
    same = score(a, b)
    ix = other_map(world)
    assert (world[ix] != world).all()
    diff = score(a, b[ix])
    if truth is None:
        truth = MOVES[lab.numpy()]
    changed = (truth != 0).any(1)
    pick = same[:, :-1].argmax(1)
    err = (MOVES[pick] != truth).any(1)
    rows = {}
    for frac in (0.5, 0.9, 0.99):
        good = same[:, :-1].max(1) >= frac
        rows[str(frac)] = dict(
            n=len(a),
            changed=int(changed.sum()),
            accepted=int(good.sum()),
            bad=int((good & err).sum()),
            recovered=int((good & ~err & changed).sum()),
            false_moves=int((good & ~changed & err).sum()),
            false_other=int((diff[:, :-1].max(1) >= frac).sum()),
            fallback_errors=int((good & err | ~good & changed).sum()),
        )
    return rows, dict(guess=MOVES[pick], accept=same[:, :-1].max(1), other=diff[:, :-1].max(1))


def main():
    d = get_data(panels[3][1], panels[3][2], True)
    model = fit(d)
    torch.save(model.state_dict(), root / "run" / "reg_with_null.pt")
    origin = np.load(root / "origin_events.npz")
    report = {}
    raw = {}
    for name, path, groups in panels:
        if name in ("older_train", "correlated"):
            continue
        arr = get_data(path, groups, False)
        np.testing.assert_array_equal(arr[-1].numpy(), origin[name + "_world"])
        report[name], s = measure(model, arr, origin[name + "_truth"])
        raw.update({name + "_" + a: v for a, v in s.items()})
        print(name, report[name]["0.9"], flush=True)
        if name == "phase2_judge":
            report["reacquire"], _ = measure(model, get_data(path, groups, True))
    np.savez_compressed(root / "abstain.npz", **raw)
    (root / "abstain.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
