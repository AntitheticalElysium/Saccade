"""Whole policy acquisition with a live context, publication at 64, a reset and a change of weights.
No parameter, trajectory or release can escape this measurement.
"""

import tempfile
from pathlib import Path
import sys
import gc
import time
from dataclasses import fields
from runtime import M, TR, D, FAST, torch, np, check, save, configuration, install, optimized, OUT
import card
from saccade import gaze_credit as GC, predictive_eye as PE


def loan(version=4):
    return torch.load(
        card.PILOT.with_name(f"ckpt_{version:02d}.pt"), weights_only=False, map_location="cpu", mmap=True
    )["fixation_controller"]


def prepare(m, cfg, dev, episodes, count=16, warm=13):
    fore = 8
    streams = D.Streams(episodes, count, fore, seed=98, sensor=None)
    ledger = m.denoiser.place.store(count, 1265, dev, blank=fore)
    m.belief.recollection.room = ledger.world.shape[1]
    carry = m.belief.initial(count, dev)
    cache = torch.zeros(count, 9, 256, device=dev)
    record = m.record.zero(count, dev)
    m.denoiser.place.fields.join(25_600_000)
    m.denoiser.place.fields.watching = False
    for j in range(warm + 1):
        c = streams.next(64 if j < warm else 256)
        with TR.autocast(dev, cfg):
            info = {
                k: torch.as_tensor(c[k][:, 7:9], device=dev)
                for k in ("reward", "terminated", "first", "valid", "prev_action")
            }
            m.denoiser.place.settle(
                ledger,
                info,
                1,
                m.outcome.surprise(cache[:, -1], info["reward"][:, 1], info["terminated"][:, 1]),
            )
        if j == warm:
            with TR.autocast(dev, cfg):
                past = m.belief.recollection.past(ledger, 1265)
            carry = (*carry[:-1], past)
            break
        for lane in range(0, count, 8):
            rows = slice(lane, lane + 8)
            part = {k: q[rows] for k, q in c.items()}
            _, st, cache[rows], record[rows] = TR.p1_losses(
                m,
                part,
                M.carry_rows(carry, rows),
                cache[rows],
                cfg,
                np.zeros(len(part["action"]), bool),
                j,
                record[rows],
                ledger.lanes(rows),
            )
            M.carry_put(carry, rows, st)
        ledger.t += 64
    assert ((past.born >= 0).sum(1) == warm * 64).all()
    assert not warm == 13 or c["first"][:, 8:].sum() == count
    return c, carry, cache, record


def episode(m, cfg, start, dev, tag, run, bench):
    c, carry, cache, record = start
    t = {
        k: torch.as_tensor(c[k], device=dev)
        for k in (
            "frames",
            "prev_action",
            "first",
            "valid",
            "reward",
            "terminated",
            "action",
            "felt",
            "position",
            "world",
        )
    }
    # Two sites each before and after each write boundary.
    sites = np.stack(
        [np.arange(16), np.array([8, 69, 70, 71, 72, 73, 134, 135, 136, 137, 173, 177, 199, 200, 201, 262])],
        1,
    )

    def new():
        return GC.Credit(c, sites, 133, dev, alternatives=4)

    def actor(eye, seed, pulse=False):
        before = tuple(type(z)(*(getattr(z, f.name).clone() for f in fields(z))) for z in carry)
        gen = torch.Generator(device=dev).manual_seed(seed)
        u = torch.rand((len(c["frames"]), 256), device=dev, dtype=torch.float64, generator=gen)
        audit = new()
        choice, prob = eye.rollout(
            t, 8, before, cache, record, u, cfg["shortcut"]["context_signal"], seed + 2, audit
        )
        if pulse:
            assert len(audit.snap) == 16
            return dict(
                look=choice.cpu().numpy().astype(int),
                prob=prob.cpu().numpy(),
                p=torch.cat([a[1] for a in audit.snap.values()]).float().cpu().numpy(),
                feature=torch.cat([a[2] for a in audit.snap.values()]).float().cpu().numpy(),
            )

    times = []
    table = []

    def seteye(controller, state):
        controller.published.load_state_dict(state["candidate"])
        controller.mixture.fill_(0.8)
        for k in ("mean", "std", "scale"):
            getattr(controller, k).copy_(state[k])

    eye = PE.Controller(m, cfg, run, dev, 1)
    weight = m.belief.mixers[0].core.in_proj.weight
    old = weight.clone()
    try:
        with optimized(tag):
            seteye(eye, loan(4))
            table.append(actor(eye, 1553, True))
            weight[::2].mul_(0.8)
            table.append(actor(eye, 1553, True))
            weight.copy_(old)
            seteye(eye, loan(3))
            table.append(actor(eye, 1554, True))
            torch.cuda.synchronize()
            for _ in range(bench):
                then = time.monotonic()
                actor(eye, 1553)
                torch.cuda.synchronize()
                times.append(time.monotonic() - then)
    finally:
        weight.copy_(old)
    return times, {k: np.stack([v[k] for v in table]) for k in table[0]}


@torch.no_grad()
def compare(tag, arms):
    check()
    torch.cuda.set_per_process_memory_fraction(0.86)
    TR.pin_kernels()
    cfg = configuration()
    dev = torch.device("cuda")
    torch.manual_seed(9471)
    net = M.M0(cfg)
    card.lend(net)
    net.to(dev).eval().requires_grad_(False)
    eps = D.load_split(cfg)["train"][:72]
    with install(FAST), tempfile.TemporaryDirectory(prefix="check-", dir=OUT) as folder:
        state = prepare(net, cfg, dev, eps)
        results = {}
        for option in ["reference", *arms]:
            gc.collect()
            torch.cuda.empty_cache()
            times, table = episode(net, cfg, state, dev, option, Path(folder), 3)
            if option == "reference":
                ref = table
            diff = {
                k: float(np.linalg.norm((v - ref[k]).ravel()) / max(1e-12, np.linalg.norm(ref[k].ravel())))
                for k, v in table.items()
            }
            moved = float(
                np.linalg.norm((table["p"][0] - table["p"][1]).ravel())
                / np.linalg.norm(table["p"][0].ravel())
            )
            results[option] = dict(
                times=times,
                rel=diff,
                changed=int((table["look"] != ref["look"]).sum()),
                prob_max=np.abs(table["prob"] - ref["prob"]).max(),
                looks=ref["look"].size,
                probe=moved,
            )
            print(option, np.round(times, 3), results[option]["changed"], diff["p"], moved, flush=True)
            save(tag, results)


if __name__ == "__main__":
    compare(sys.argv[1], sys.argv[2:])
