"""Independent verification, starting from per-walk arrays rather than the published score table."""

from pathlib import Path
import numpy as np, json, hashlib

G = Path(__file__).parent
S = G / "run"


def checksum(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check():
    a = json.loads((G / "confirmation_results.json").read_text())
    ref = json.loads((G / "confirmation_check.json").read_text())["signature"]
    repo = G.resolve().parents[2]
    plan = {
        "initial": (1, 5, 9, 13, 18, 22),
        "confirm": tuple(j for j in range(24) if j not in (1, 5, 9, 13, 18, 22)),
    }
    previous = {(g, j) for g in range(2, 6) for j in plan["initial"]}
    fresh = {(g, j) for g in range(2, 6) for j in plan["confirm"]}
    assert set(map(tuple, a["check"]["walks"])) == fresh and not fresh & previous
    # All trial streams from the terminal treatment use the exact same checkpoint.
    assert checksum(repo / "artifacts/saccade_ap16_maze/p1_world1/ckpt_10.pt") == ref["source"]["state"]
    for filename, value in ref["source"]["h"].items():
        assert checksum(G / filename) == value
    expected = {
        "special": "terminal.py",
        "loader": "terminal_final.py",
        "calibrator": "trust_fit.json",
        "observer": "../20261228_aw16_motor/live.py",
        "cpu": "../20261228_aw16_motor/processor.py",
        "formula": "../20261223_writer_review/cpu.py",
        "density": "run/interval/density/True-joint-interval-120.pt",
        "reducer": "run/admission.so",
        "temporal": "run/motion/confidence-time-120.pt",
        "compare": "run/align/support-correct-120.pt",
    }
    linked = S / "motion/relations"
    assert checksum(linked / "persistent-linked-120.pt") == ref["net"]
    calib = linked / "calibrated-persistent-linked-120.json"
    assert checksum(calib) == checksum(G / "linked_calibration.json")
    for key, file in expected.items():
        assert checksum(G / file) == ref["source"][key]
    assert checksum(G / "confirmation.py") == ref["program"] and checksum(G / "relative.py") == ref["rela"]
    audit = {}
    for sensor in ("poor", "good", "clean"):
        stats = {}
        uniform = []
        for g, j in sorted(fresh):
            with np.load(S / "confirm" / f"{g}-{j}-{sensor}.npz") as z:
                assert json.loads(str(z["header"])) == ref
                assert np.all(np.isfinite(z["errors"])) and z["errors"].shape == (8, 7, 81)
                uniform.extend(z["variation"])
                names = list(map(str, z["labels"]))
                assert names == ["file", "off", "move", "trust", "both", "center", "linked"]
                frame = z["kind"]
                for label, ok in (("return", frame == 4), ("recent", frame == 2), ("all", frame >= 0)):
                    stats.setdefault(label, []).append(z["errors"].transpose(0, 2, 1)[ok].astype(float))
        audit[sensor] = dict(steps=len(uniform), different_uniform=int(np.sum(uniform)))
        assert len(uniform) == a["check"]["steps"]
        for label, walks in stats.items():
            values = np.concatenate(walks)
            assert len(values) == a["all"][label]["cells"]
            target = a["all"][label][sensor]
            for name, x in zip(names, values.T):
                assert abs(x.mean() - target["error"][name]) < 1.0e-9
            for key in [
                "link_time",
                "link_trust",
                "link_off",
                "link_center",
                "center_off",
                "both_off",
                "both_trust",
            ]:
                n, m = key.split("_")
                i = names.index({"link": "linked"}.get(n, n))
                j = names.index({"time": "both"}.get(m, m))
                assert (
                    abs((values[:, i].mean() / values[:, j].mean() - 1) - target[key]["relative"][0]) < 1.0e-8
                )
                assert target[key]["wins"] == sum(x[:, i].sum() < x[:, j].sum() for x in walks)
            audit[sensor][label] = dict(cells=len(values), walks=len(walks))
        print(sensor, audit[sensor])
    assert (
        a["all"]["return"]["cells"]
        + json.loads((G / "terminal_results.json").read_text())["poor"]["all"]["return"]["cells"]
        == 6928
    )
    assert a["passes"] == (
        (a["all"]["recent"]["poor"]["link_time"]["relative"][2] < 0)
        and (a["all"]["return"]["poor"]["link_time"]["relative"][2] <= 0.02)
    )
    report = dict(
        checkpoint=ref["source"]["state"],
        primary=a["passes"],
        calibration_at_audit=checksum(calib),
        disjoint=True,
        exposures=audit,
        files=72 * 3,
        complete_cells=6928,
    )
    (G / "check_final.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    check()
