"""Sanity checks on the intervention. Run on TRAIN with a fitted model, never live GPU."""

import torch, numpy as np
import assay as A
import binding as B
from binding import E


@torch.no_grad()
def run():
    net, _, _ = A.network(2)
    deck = A.Context(net.belief.mixers[-1], [10])
    # Data loading for the training check uses only the first shard below.
    q = B.assemble([10], "mixed", 120)
    q = A.only(q, torch.arange(24))
    r = {10: torch.from_numpy(A.scores(10))}
    for arm in ("conditional", "direct"):
        model, at = A.load_model(net, arm, 120)
        raw = q["file"].clone()
        z = A.predict(model, net, deck, q, 0, arm, True, r)
        assert torch.equal(raw, q["file"])
        ref, num = A.maperr(q, "correct"), A.maperr(q, "estimated")
        assert np.max(abs(ref)) == 0.0 and np.abs(num).max() > 0.1
        x, st = deck.pull(q["id"], q["t"], 8)
        h = model.signal(q["cue"], q["file"], q["message"][:, 0])
        # Reverse the presentation order. Only the order of answer slots should change.
        p1, b1 = model(x, st, q["cue"], raw, q["message"][:, 0])
        p2, b2 = model(x, st, q["cue"].flip(1), raw.flip(1), q["message"][:, 0].flip(1))
        err = float((p1 - p2.flip(2)).abs().max())
        assert err < 1e-4
        # Vary the last command and the following observations. No output at or before four steps may move.
        altered = x.clone()
        altered[:, 9:] += torch.randn_like(x[:, 9:]) * 20
        p3, b3 = model(altered, st, q["cue"], raw, q["message"][:, 0])
        assert (p1[:, 0] - p3[:, 0]).abs().max() < 1.0e-5 and (p1[:, 1] - p3[:, 1]).abs().max() > 1.0e-4
        print(
            arm,
            "order",
            err,
            "prefix",
            float((p1[:, 0] - p3[:, 0]).abs().max()),
            "later",
            float((p1[:, 1] - p3[:, 1]).abs().max()),
        )
        # At a fixed state and sensory cue, a direct output cannot read the old location again.
        assert model.answer(b1, q["cue"]).equal(p1)
        # A missing image is a different intervention from discarding every link.
        print(arm, at, len(z), np.asarray(z["drift"]).mean(), np.mean(z["after"]))


if __name__ == "__main__":
    run()
