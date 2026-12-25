"""AP1 read-only prospective access test. No observations, rewards or simulated writes after the cut."""

from .common import C, guard, log, torch, np, archive, save, OUT
from .dataset import read
from .starts import burn
import time
import sys


def locomotion():
    tr = read("train")
    a = tr["target"]
    x = tr["movement"]
    empirical = torch.zeros(17, 2, dtype=x.dtype)
    for c in a.unique():
        values, count = torch.unique(x[a == c], dim=0, return_counts=True)
        empirical[c] = values[count.argmax()]
    return empirical


@torch.no_grad()
def read_here(m, st, ts, pose):
    bank = st.bank.fork()
    old = bank.W
    bank.pending = []
    fix = torch.ones(len(pose), 1, 2, dtype=torch.long)
    bank.read(pose, ts, bank.uid[:, None], fix)
    assert torch.equal(old, st.bank.W) and torch.equal(old, bank.W)
    place = m.denoiser.place
    theta = place.location.phase(pose)
    out = []
    base = []
    for s, store in enumerate(place.stores):
        out.append(bank.reads[s][:, 0, :81])
        base.append(place.tokens(place.feature(s, theta) @ store.W2_0.T, fix)[:, 0, :81])
    value = torch.cat(out, -1)
    prior = torch.cat(base, -1)
    return torch.cat((value, value - prior), -1).half()


def plans():
    games = archive("pair_games")
    panel = games["rows"]
    # Only the externally offered controls, lengths and current game/timestep go to the prefix runner.
    cmd = panel[:, 3:5] + 1
    horizon = np.array([5, 5, 4, 4])[cmd - 1]
    return panel[:, :2], cmd, horizon


@torch.no_grad()
def run(smoke):
    guard()
    emp = locomotion()
    table, actions, dist = plans()
    assert (emp[actions].abs().sum(-1) > 0).all()
    d = C.Data()
    m, _, _ = C.make()
    for j, take in enumerate(table[:, 1].argsort().reshape(-1, 4)):
        name = f"prospect{j:03d}"
        if (OUT / (name + ".npz")).exists() and not smoke:
            continue
        guard()
        tic = time.monotonic()
        rows = table[take].copy()
        rows[:, 1] += 1
        st = burn(m, d, rows, 8791000 + 1000 * j)
        ts = torch.tensor(rows[:, 1, None] - 1)
        now = read_here(m, st, ts, st.pos)
        poses = st.pos + emp[actions[take]] * (torch.tensor(dist[take]) - 1)[:, :, None]
        future = torch.stack([read_here(m, st, ts, z[:, None]) for z in poses.unbind(1)], 1)
        # Check repeatability and no writes.
        torch.testing.assert_close(now, read_here(m, st, ts, st.pos), rtol=0, atol=0)
        assert len(st.bank.pending) == 5
        rec = dict(
            idx=take,
            game=rows[:, 0],
            ts=ts.numpy(),
            current=now.numpy(),
            prospective=future.numpy(),
            action=actions[take],
            horizon=dist[take],
        )
        log(j, rows[:, 1].max(), round(time.monotonic() - tic, 1), float(future.float().square().mean()))
        if smoke:
            return
        save(name, **rec)


if __name__ == "__main__":
    run("--smoke" in sys.argv)
