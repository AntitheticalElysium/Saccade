"""CPU full ledger versus differing sampled budgets. Fixed actions and teacher. No parameters updated."""

import sys, gc
from records import D, np, load
from maze_cpu import note, net, MO, EX, prep, prior, torch
from sampling import change
from unittest.mock import patch

MODES = dict(
    complete=None,
    usual=(5120, 0, 5120),
    second=(5120, 0, 5120),
    exam=(8192, 0, 8192),
    adjusted=(8192, 0, 5120),
    small=(1280, 0, 5120),
    linear=(1280, 1, 5120),
    q640=(640, 2, 5120),
    q1280=(1280, 2, 5120),
    q2560=(2560, 2, 5120),
)


@torch.no_grad()
def decide(w, st, win, a, name, mode):
    mo = w.motor
    fn = change(MO.Motor.remember, mode) if mode else MO.Motor.remember
    m = mode[0] if mode else None
    u = torch.rand(64, m, generator=torch.Generator().manual_seed(a + 974691 * (name == "second"))) if mode else None
    steps = 6 if mode is None else 64
    results = []
    past = None
    with patch.object(MO.Motor, "remember", fn):
        for start in range(0, 64, steps):
            sl = slice(start, start + steps)
            piece = win.seen if steps == 64 else MO.Seen(**MO.each(win.seen.__dict__, lambda z: z[:, sl]))
            logits, _, past = mo(w.fields, st, piece, past, draw=None if mode is None else u[sl], every=mode is None)
            results.append(logits[0])
    return torch.cat(results)


@torch.no_grad()
def run(n):
    model, cfg, w = net(2)
    tape = load("maze", 2, "how-motor")["rows"]
    worlds = np.unique(tape[:, 0].astype(int))
    for num, i in enumerate(worlds[:n]):
        dest = D / "run" / f"budget_{i}.npz"
        if dest.exists():
            continue
        life, st, episode = prep(i, model, cfg)
        rows = []
        scores = []
        for a in prior(i)[[1, 5]]:
            w.motor.entries = 5120
            win = EX.Window(model, cfg, life, st, 0, int(a))
            if not num:
                ref = EX.answer(w, win, keep=False)
            values = []
            for name, mode in MODES.items():
                out = decide(w, st, win, int(a), name, mode)
                if name == "usual" and not num:
                    torch.testing.assert_close(ref, out, rtol=0, atol=0)
                if name == "complete" and not num:
                    # Compare the tiled replay to an untiled initial portion.
                    sl = slice(0, 9)
                    short = MO.Seen(**MO.each(win.seen.__dict__, lambda z: z[:, sl]))
                    y = w.motor(w.fields, st, short, every=True)[0][0]
                    torch.testing.assert_close(out[sl], y, rtol=0, atol=0.003)
                if not num:
                    note(name, a)
                values.append(out)
            mask = (tape[:, 0] == i) & (tape[:, 1] >= a + 8) & (tape[:, 1] < a + 64)
            assert mask.sum() == 56
            scores.append(torch.stack(values, 1).numpy()[8:])
            rows.append(tape[mask])
            del win, values
            note(i, int(a), "full reference, both draws and all budgets")
        np.savez_compressed(dest, scores=np.concatenate(scores), tape=np.concatenate(rows), arms=list(MODES))
        del life, st
        gc.collect()
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 48)
