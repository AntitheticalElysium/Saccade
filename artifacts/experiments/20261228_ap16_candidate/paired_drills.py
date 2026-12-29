"""A separate cross-panel comparison, in addition to the literal reduced-panel restart.
Both used real decisions. The number of windows, logging bytes and monitor results differ.
"""

from pathlib import Path
import json
import final_check as test
from resume import fingerprint
import torch

HERE = Path(__file__).parent.resolve()


def compare():
    def load(name):
        return json.loads((HERE / (name + ".json")).read_text())

    small, full = map(load, ["final_held", "final_direct"])
    assert small["digest"] == full["digest"] == test.entry.proposal()["identity"]
    assert all(small["matched"].values())

    def learning(trial):
        return [
            {k: v for k, v in r.items() if k not in ("sec_per_update", "peak_gib")}
            for r in trial["ledgers"]["training"]
        ]

    def eye(name):
        data = torch.load(
            HERE / "run" / name / "latest.pt", map_location="cpu", weights_only=False, mmap=True
        )
        return data["fixation_controller"]

    raw, checked = eye("held/whole"), eye("direct/pieces")
    assert raw.keys() == checked.keys()
    keys = {k: fingerprint(raw[k]) == fingerprint(checked[k]) for k in raw}
    changed = {k for k in keys if not keys[k]}
    settings = {k for k in raw["settings"] if raw["settings"][k] != checked["settings"][k]}
    assert settings == {"release"}
    group = {k: v == full["groups"][k] for k, v in small["groups"].items()}
    record = dict(
        trajectory=learning(small) == learning(full),
        trace=small["ledgers"]["trace"] == full["ledgers"]["trace"],
        group=group,
        eye=keys,
        changed=sorted(changed),
        release=[i["served_version"] for i in full["gate"]],
    )
    (HERE / "paired_drills.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(record)
    assert record["trajectory"] and record["trace"]
    assert all(q for k, q in group.items() if k not in ("cfg", "fixation_controller"))
    assert changed.issubset({"log_bytes", "settings"})


if __name__ == "__main__":
    compare()
