"""Preserve split, law, timing, sample and checkpoint identity with no large rollout files."""

from layout import ROOT, RUN
import json
import hashlib
import numpy as np


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summary():
    batches = []
    paths = [
        ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt",
        ROOT.parent / "20261217_learned_place_read/run/coef.pt",
        ROOT.parent / "20261217_learned_place_read/run/s1/results.reader.pt",
    ]
    for i in range(9):
        rec = json.loads((RUN / f"batch{i}.json").read_text())
        rec["encode"] = json.loads((RUN / f"enc{i}.json").read_text())
        rec["split"] = "train" if i < 4 else "valid" if i == 4 else "test"
        with np.load(RUN / f"meta{i}.npz") as z:
            usable = z["valid"]
            assert np.all((z["length"] - 1 - z["done"].sum(1) + (z["done"] & z["final"]).sum(1)) == 5000)
            assert (z["first"][:, 1:] == (z["done"][:, :-1] & usable[:, 1:])).all()
            assert not z["delta"][z["first"]].any()
            rec["events"] = int(usable.sum())
            rec["displaced_events"] = int((usable & ~z["anchor"]).sum())
            rec["verified_lives"] = int((z["first"] & z["anchor"]).sum())
        batches.append(rec)
    assert len(set(h for b in batches for h in b["hashes"])) == 216
    result = dict(batches=batches, sha256={p.name: digest(p) for p in paths})
    print(
        {
            k: sum(b[k] for b in batches)
            for k in ["steps", "ends", "offsets", "events", "displaced_events", "verified_lives"]
        }
    )
    print(sum(r["encode"]["t"] for r in batches))
    (ROOT / "acquisition.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    summary()
