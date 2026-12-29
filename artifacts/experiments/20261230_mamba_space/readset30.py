"""Read and cross-check all completed members of the same comparison, under one process budget."""

import sys, gc, json, hashlib
from pathlib import Path
from base30 import HERE, OLD, RUN, GPU, sha, save
import audit30 as reliability
import assess30 as checks
import direction30


def run(key):
    assert not GPU
    spec = json.loads((HERE / (key + ".json")).read_text())
    names = list(spec["arms"])
    reliability.run(key, names)
    cohorts = ["study-direct", "study-joint", "study-local", "study-parent"]
    if key != "restart":
        cohorts += ["restart-warm", "restart-reset", "restart-large"]
    current = [key + "-" + name for name in names]
    if spec["spec"]["groups"] == 480:
        current += [stem + "-120" for stem in current]
    prior = []
    for name in current:
        for kind in ("effects_", "direction_"):
            p = HERE / (kind + name + ".json")
            if p.exists() and key == "restart":
                prior.append((p, sha(p)))
        peers = [n for n in [*cohorts, *current] if n != name]
        checks.compare(name, peers)
        direction30.run(name)
        gc.collect()
    for path, value in prior:
        assert sha(path) == value, (str(path), value, sha(path))
    print("scored", key, len(current), "checks", len(prior), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
