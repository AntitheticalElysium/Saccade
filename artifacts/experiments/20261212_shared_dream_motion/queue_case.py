"""Single owner per evaluation file; completed cases can be resumed by another worker."""

import fcntl

from .common import OUT


def execute(seed, panel, kind, draws=2, other="none", slow=None, opportunistic=False):
    from .rollouts import main

    locks = OUT / ".parts" / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    name = f"{seed}_{panel}_{kind}_{other}_{slow or 'own'}"
    with (locks / name).open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if opportunistic else 0))
        except BlockingIOError:
            return False
        file = OUT / (f"dream_{seed}_{panel}_{kind}_{other}" + (f"_slow_{slow}" if slow else "") + ".npz")
        if file.exists():
            return False
        main(seed, panel, kind, draws, other, slow)
        return True
