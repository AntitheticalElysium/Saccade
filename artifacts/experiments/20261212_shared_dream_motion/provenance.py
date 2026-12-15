"""Pin weights, eye versions, primary roots and the independent control splits."""

import hashlib
import json

import torch

from .common import ORIG, OUT


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def main():
    result = {}
    for writer in ("ridge", "mub_min"):
        for seed in (73034, 94673):
            label = f"{writer}_{seed}"
            root = ORIG / f"train_{label}_96_16"
            state = torch.load(root / "eye.pt", map_location="cpu", mmap=True, weights_only=False)
            same = all(torch.equal(state["candidate"][k], state["published"][k]) for k in state["candidate"])
            paths = [
                root / "world.pt",
                root / "eye.pt",
                ORIG / "probes" / f"{label}.pt",
                OUT / f"prior_{label}.pt",
                OUT / f"calibrated_{label}.pt",
            ]
            result[label] = dict(
                candidate_version=state["version"],
                served_version=state["served_version"],
                equal=same,
                evaluation_head="candidate",
                sha256={f.name: sha(f) for f in paths},
            )
    groups = json.load(open(ORIG / "panels.json"))["panels"]
    roots = {
        name: [row["key"] for row in groups[name]["items"][:32]] for name in ("ordinary", "load", "replicate")
    }
    roots["screen"] = sorted(set(row["ep"] for row in json.loads((OUT / "screen_roots.json").read_text())))
    assert len(set().union(*roots.values())) == sum(len(x) for x in roots.values()) == 112
    result["episode_ids"] = roots
    (OUT / "provenance.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
