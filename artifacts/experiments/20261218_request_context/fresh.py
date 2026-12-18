"""Collect and encode four fresh test batches with Phase 2's collect.py and encode.py, unchanged except for
the output folder and the batch count (13 instead of 9; batches 0-8 are linked and skipped). Keys
21826019-21826022 and rule seeds 21827019-21827022 follow Phase 2's scheme and were never used.
Usage: fresh.py collect | encode | verify"""

import sys
import builtins
import json
import data_dir as D

sys.path.insert(0, str(D.PHASE2))
D.links()


def thirteen(*a):
    return builtins.range(13) if a == (9,) else builtins.range(*a)


def collect():
    import collect as C  # Phase 2 collect.py

    C.RUN = D.DATA
    C.range = thirteen
    C.main(False)


def encode():
    import encode as E  # Phase 2 encode.py

    E.RUN = D.DATA
    E.range = thirteen
    E.addresses = lambda mem: None  # calibration.npz already exists in Phase 2; never rewrite it
    E.main()


def verify():
    import numpy as np

    hashes = []
    out = []
    for g in range(13):
        rec = json.loads((D.DATA / f"batch{g}.json").read_text())
        hashes += rec["hashes"]
        if g not in D.FRESH:
            continue
        assert (D.DATA / f"enc{g}.json").exists()
        with np.load(D.DATA / f"meta{g}.npz") as z:  # Phase 2 acquisition.py checks
            usable = z["valid"]
            assert np.all((z["length"] - 1 - z["done"].sum(1) + (z["done"] & z["final"]).sum(1)) == 5000)
            assert (z["first"][:, 1:] == (z["done"][:, :-1] & usable[:, 1:])).all()
            assert not z["delta"][z["first"]].any()
            out.append(dict(g=g, events=int(usable.sum()), displaced=int((usable & ~z["anchor"]).sum()),
                            lives=int((z["first"] & z["anchor"]).sum()), ends=rec["ends"],
                            variants=int(z["variant"].sum()), eps=rec["eps"][:3]))
    assert len(set(hashes)) == len(hashes) == 13 * 24, "a fresh world repeats an earlier map"
    print(json.dumps(out, indent=1))
    (D.HERE / "fresh_worlds.json").write_text(json.dumps(dict(batches=out, unique_maps=len(set(hashes))), indent=1) + "\n")


if __name__ == "__main__":
    {"collect": collect, "encode": encode, "verify": verify}[sys.argv[1]]()
