"""Price the original loader separately from the in-memory training clock."""

from pathlib import Path
import time, json, numpy as np, yaml
from saccade import data as D
from workload import count

root = Path(__file__).resolve().parent


def measure():
    cfg = yaml.safe_load(Path("saccade/m0.yaml").read_text())
    start = time.monotonic()
    eps = D.load_split(cfg)["train"]
    init = time.monotonic() - start
    rows = {}
    for L in (64, 256):
        s = D.Streams(eps, 16, 8, 55411, sensor=cfg["memory"]["sensor"])
        dt = []
        for i in range(1 + 65536 // (16 * L)):
            a = time.monotonic()
            v = s.next(L)
            assert v["valid"][:, 8:].all()
            dt.append(time.monotonic() - a)
        rows[L] = dict(
            first=dt[0],
            seconds=sum(dt[1:]),
            mean=np.mean(dt[1:]),
            p90=float(np.percentile(dt[1:], 90)),
            extra=np.sum(dt[1:]) / 65536 * 12.8e6 / 3600,
        )
        print(L, rows[L], flush=True)
    trace = list(
        map(json.loads, (root.parents[1] / "saccade_ap1/p1_world1/log.jsonl").read_text().splitlines())
    )
    duration = {r["update"]: r["sec_per_update"] for r in trace if "sec_per_update" in r}
    diff = []
    for r in trace:
        if "eye_release_seconds" in r and r["update"] + 25 in duration:
            q = r["update"]
            d = duration[q + 25] - np.median([duration[q + j] for j in [50, 75, 100, 125]])
            diff.append(float(25 * d))
    report = dict(
        load=init,
        loader=rows,
        post_release_seconds=diff,
        typical_extra=max(0, float(np.median(diff))) * 10 / 3600,
    )
    print(init, report["post_release_seconds"])
    (root / "input_clock.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    measure()
