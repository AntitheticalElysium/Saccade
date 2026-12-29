"""Use freshly drawn recurrent weights within an otherwise unchanged AP1.6. No model fitting."""

from base30 import C, D, TR, M, E, T, torch, sha, save, HERE, RUN
from unittest.mock import patch
from copy import deepcopy
import private30 as P
import linear30 as L
import twodates30 as T2
from inspect30 import clear

ORIGINAL = E.opened


def loan(config, label, step=None):
    assert config == "study.json" and label == "reservoir" and step is None
    model, head, arm, pin = ORIGINAL(config, "parent")
    assert pin == D.SHA
    torch.manual_seed(40017)
    blank = M.M0(deepcopy(model.cfg))
    before = T.digest(model.belief.mixers.parameters())
    rest = lambda: T.digest(
        [v for k, v in model.named_parameters() if not k.startswith("belief.mixers.")]
    )
    hold = rest()
    model.belief.mixers.load_state_dict(blank.belief.mixers.state_dict())
    new = T.digest(model.belief.mixers.parameters())
    assert hold == rest() and new != before
    assert new == T.digest(blank.belief.mixers.parameters())
    assert not any(v.requires_grad for v in model.parameters())
    save(
        "reservoir_check",
        dict(
            original=before,
            replacement=new,
            unchanged=hold,
            source=sha(__file__),
            parent=pin,
        ),
    )
    return model, head, arm, new


if __name__ == "__main__":
    with patch.object(E, "opened", loan):
        P.collect("reservoir")
    clear()
    L.run("reservoir")
    clear()
    T2.run("reservoir")
