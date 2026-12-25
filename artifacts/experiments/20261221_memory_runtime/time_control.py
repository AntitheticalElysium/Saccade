"""Can the frozen time bases retrieve a named interval? Artificial geometry check, no Saccade weights here."""

from age import *


def solve(kind, period):
    # 8 different temporal requests. Pick one of 12 random past occurrences.
    # First demand matches log-distance, second is a relative phase with a 128-step period.
    np.random.seed(5248)
    a = np.rint(np.exp(np.random.uniform(np.log(5), np.log(5000), (30000, 12)))).astype(int)
    ids = np.random.randint(0, 8, len(a))
    aim = np.geomspace(8, 3000, 8)[ids]
    if period:
        score = np.cos(
            (a - 16 * ids[:, None]) * 2 * np.pi / (np.geomspace(4, 8192, 8)[3] if period == 2 else 128)
        )
    else:
        score = -np.abs(np.log(a) - np.log(aim[:, None]))
    target = torch.tensor(score.argmax(1))
    if kind == "none":
        return float((target[24000:] == 0).float().mean())
    table = features(kind, torch.arange(5001)).double()
    buf = table[torch.tensor(a)]
    coef = torch.zeros(8, table.size(1), dtype=torch.float64, requires_grad=True)
    if kind == "log":
        coef = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
        ids = ids * 0
    opt = torch.optim.LBFGS([coef], max_iter=100, line_search_fn="strong_wolfe")

    def scoref():
        return (buf * coef[ids][:, None, :]).sum(2)

    def f():
        opt.zero_grad()
        loss = F.cross_entropy(scoref()[:24000], target[:24000]) + coef.square().mean() * 1.0e-5
        loss.backward()
        return loss

    opt.step(f)
    return float((scoref()[24000:].argmax(1) == target[24000:]).double().mean())


if __name__ == "__main__":
    torch.set_num_threads(2)
    results = {
        job: {k: solve(k, per) for k in ["none", "log", "fields", "phase"]}
        for job, per in [("lag", False), ("period", True), ("on_grid", 2)]
    }
    print(results)
    save("temporal_geometry", results)
