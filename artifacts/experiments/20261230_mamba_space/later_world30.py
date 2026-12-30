"""Only the comparison path to the neural state is changed. Reuse the locked panels, views and reports."""

from base30 import (
    C,
    D,
    E,
    F,
    TR,
    HERE,
    RUN,
    OLD,
    torch,
    np,
    sha,
    save,
    GPU,
    check,
    replacement,
)
import cues30 as U
import revision_tape as V
import reconsider29 as Y
import develop30 as A
from unittest.mock import patch
import json, sys

PANELS = ("dev_poor", "probe_poor", "dev_good")


def switcher(head):
    original = head.encode

    def switches(masks, device):
        tape = torch.as_tensor(masks, dtype=torch.bool, device=device)

        def suppress(data, t):
            # A date equal to the current one is the standard no-comparison flag.
            normal = original(data, t)
            old = data["selected"]
            stamp = t + torch.arange(old.shape[1], device=device)[None, :, None]
            altered = {
                **data,
                "selected": torch.where(
                    tape[:, t : t + old.shape[1]], stamp.to(old.dtype), old
                ),
            }
            # All estimates, old proposals, confidences, and direct active state updates other
            # than the neural input are computed from the original features.
            affected = original(altered, t)
            return *normal[:-1], affected[-1]

        return patch.object(head, "encode", suppress)

    return switches


def make_episode(src, label, head):
    return replacement(
        U.episode,
        [
            ('arm.name in ("direct", "joint")', "True"),
            (
                'D.RUN / "evaluation-dev" / ("study-" + arm.name)',
                'evalfolder / "evaluation-dev" / label',
            ),
        ],
        label=label,
        evalfolder=src,
        switches=switcher(head),
    )


def answer(model, head, arm, g, j, panel, rows, batch, verify=False, *, family):
    fn = make_episode(
        (D.RUN if family == "study" else RUN), family + "-" + arm.name, head
    )
    return fn(model, head, arm, g, j, panel, rows, batch, verify)


def proof():
    TR.pin_kernels()
    out = {}
    for key in ("direct", "joint"):
        mod, h, arm, digest = E.opened("study.json", key)
        g, j, rows = next(U.panels("dev_poor"))
        row = {k: v[:2] for k, v in rows.items()}
        base = U.episode(mod, h, arm, g, j, "dev_poor", row, 2, True)
        new = answer(mod, h, arm, g, j, "dev_poor", row, 2, True, family="study")
        assert all(np.array_equal(base[k], new[k]) for k in base)
        out[key] = dict(
            source=digest, scored=len(base), pulse=new["moved"], gap=new["gap"]
        )
        print(key, len(base), new["moved"], flush=True)
    save(
        "later_world_check",
        dict(numeric=out, code=sha(__file__), prior=sha(U.__file__)),
    )


def run(family, key, panels):
    gate = json.loads((HERE / "later_world_check.json").read_text())
    assert gate["code"] == sha(__file__) and gate["prior"] == sha(U.__file__)

    def current(*args, **kwargs):
        return answer(*args, **kwargs, family=family)

    def load(_old, label):
        assert label == family + "-" + key
        return A.model(family + ".json", key)

    collect = replacement(
        U.collect,
        [("source=sha(__file__),", "source=sha(__file__), proof=gate,")],
        episode=current,
        gate=gate,
    )
    with patch.object(E, "opened", load):
        for p in panels:
            assert p in PANELS
            label = family + "-" + key
            collect(label, p, True)
            collect(label, p)
            U.report(label, p)


def geometric(family, key, panels):
    capture = replacement(
        V.run,
        [
            ('folder = RUN / "revisions"', 'folder = destination / "revisions"'),
            (
                'np.load(RUN / "evaluation-dev"',
                'np.load(destination / "evaluation-dev"',
            ),
            ("source=sha(__file__),", "source=sha(__file__), wrapper=wrapper,"),
        ],
        destination=RUN,
        wrapper=sha(__file__),
    )
    grade = replacement(
        Y.report,
        [
            ('path = RUN / "revisions"', 'path = destination / "revisions"'),
            (
                'checks = special.pop("items")',
                'assert special["wrapper"] == wrapper\n            checks = special.pop("items")',
            ),
        ],
        destination=RUN,
        wrapper=sha(__file__),
        write=save,
    )
    with patch.object(E, "opened", A.model):
        for p in panels:
            assert p in PANELS
            if GPU:
                capture(family + ".json", key, p)
            grade(family + "-" + key, p)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        proof()
    elif sys.argv[1] == "geometric":
        geometric(sys.argv[2], sys.argv[3], sys.argv[4:] or PANELS)
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4:] or PANELS)
