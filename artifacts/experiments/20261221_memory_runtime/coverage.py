"""Separate the costs of the deployed recipe; include the build-up of distinct places."""

from reset import *


def run():
    lines = [json.loads(l) for l in (p.parent / "saccade_ap1/p1_world1/log.jsonl").read_text().splitlines()]
    steps = []
    last = 0
    for line in lines:
        if "sec_per_update" in line:
            steps.append([line["steps"], line["update"], line["update"] - last, line["sec_per_update"]])
            last = line["update"]
    a = np.array(steps)
    hours = [float((a[a[:, 0] == k, 2] * a[a[:, 0] == k, 3]).sum() / 3600) for k in [64, 256]]
    releases = sum(r.get("eye_release_seconds", 0) for r in lines) / 3600
    print(hours, releases, sum(hours) + releases)
    report = dict(training_hours=hours, release_hours=releases)
    (root / "actual.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    run()
