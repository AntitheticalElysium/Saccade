"""Try to alter the predicted location with observations that arrive after the question.

This checks the *precomputed* geometry used by terminal.py and confirmation.py on
one TRAIN walk. The image-given update is indeed supposed to change the next answer.
"""

from unittest.mock import patch
import json
import numpy as np
import torch
from confirmation import Seven, W, T, A, HOME


def make(data, body, raw, dist, fit):
    w = W.W
    g = 10
    d = {"pose": data["pose"].copy(), "cue": data["cue"].copy()}
    ids = w.choose(d["pose"], dist)
    pred, fields = w.all_features(raw, g, d["pose"], ids, "correct")
    d.update(s=ids, correct=pred, correct_fields=fields.numpy().astype("float16"))
    with patch.object(w.E, "sensor", return_value=raw):
        return Seven((d, body), fit, g, 0)


def gap(a, b):
    return float((a - b).abs().amax())


@torch.no_grad()
def main():
    g = 10
    w = W.W
    data, body = T.sensors(g, 0, "poor", 1001)
    raw = {k: v[:2] for k, v in w.E.sensor(g).items()}
    dist = w.reach()
    fit = A.model()
    ref = make(data, body, raw, dist, fit)
    assert np.array_equal(w.choose(data["pose"], dist), data["s"])
    out = {}
    for t in [129, 257, 513, 809]:
        # Use the original incoming movement, falsify all subsequent motion, and
        # replace the *current* and all subsequent sensor images and ranges.
        record = {k: v[:1].copy() for k, v in raw.items()}
        for field in ["rgb", "correct"]:
            record[field][0, t:] = raw[field][1, t:]
        proposed = {k: data[k].copy() for k in ("pose", "cue")}
        proposed["pose"][0, t + 1 :, 1] += 3.5
        proposed["pose"][0, t + 1 :, 2] -= 0.8
        proposed["cue"][0, t:] *= -1
        test = make(proposed, body, record, dist, fit)
        early = dict(
            prefix=gap(ref.body[:t], test.body[:t]),
            state=gap(ref.states[: t + 1], test.states[: t + 1]),
            linked_state=gap(ref.h[:, : t + 1], test.h[:, : t + 1]),
        )
        for name, val in ref.deltas(t).items():
            early[name] = gap(val, test.deltas(t)[name])
        assert max(early.values()) == 0, early
        after = {k: gap(a, test.deltas(t + 1)[k]) for k, a in ref.deltas(t + 1).items()}
        # First update saturates. Require a material effect at the later three.
        if t > 129:
            assert min(after.values()) > 1e-4, after
        out[t] = {"past_and_current": early, "next_displacement": after}
        del test
    print(out)
    (HOME / "causal_check.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
