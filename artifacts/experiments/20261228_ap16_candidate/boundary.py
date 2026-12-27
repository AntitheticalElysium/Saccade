"""Make a cold learner without opening a retired result, a teacher checkpoint or an evaluation cache."""

from pathlib import Path
import sys, json
import numpy as np

here = Path(__file__).resolve().parent
blocked = []


def boundary(event, args):
    if event != "open" or not isinstance(args[0], str):
        return
    path = args[0]
    if (
        "saccade_runs/" in path
        or path.endswith((".npz", ".pt", ".pth"))
        and ("/artifacts/" in path or path.startswith("artifacts/"))
    ):
        blocked.append(path)
        raise RuntimeError("Training initialization tried to open experimental data: " + path)


if __name__ == "__main__":
    # Check the old numbering separately before closing all access to the judge.
    panel = Path.home() / ".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"
    old = None
    if panel.exists():
        with np.load(panel) as zz:
            old = zz["mazes"].copy()
    sys.addaudithook(boundary)
    import entry
    from transfer import panel as fresh

    if old is not None:
        np.testing.assert_array_equal(old, fresh)
    target = entry.proposal()
    net = entry.arm.make(entry.arm.recipe())
    assert net.sensor.mode == "off" and not any(k.startswith("motor.") for k in net.state_dict())
    assert len(net.belief.recollection.layers) == 3
    assert not blocked
    message = dict(
        sources=target["identity"],
        initialized_without_external_cache=True,
        dev_identifier_order=len(fresh) if old is not None else None,
        total=sum(q.numel() for q in net.parameters()),
        extra=sum(q.numel() for q in net.sensor.parameters()),
    )
    print(message)
    (here / "boundary.json").write_text(json.dumps(message, indent=1) + "\n")
