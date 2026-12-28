"""Carry comparison plus a strong ceiling with identity and distance given only at the old sighting."""

import numpy as np, torch, sys, json
import decode as P
from survey import turn, last_seen
from readout import summarize
from pathlib import Path


def positive(g):
    v = np.load(P.OUT / f"survey{g}.npz")
    m = np.load(P.OUT / f"rays{g}.npz")["pose"]
    x = v["xyz"][:, :, :2]
    pose = v["pose"]
    z = np.stack([last_seen(p >= 25) for p in v["all_counts"]])[:, P.PICK]
    b, c = np.arange(len(x))[:, None, None], np.arange(6)[None, None, :]
    j = np.maximum(z, 0)
    body = turn(-pose[b, j, 2], x[b, c] - pose[b, j, :2])
    # The identity and range are explicit in this ceiling. Only the last strong observation supplies them.
    place = m[b, j, :2] + turn(m[b, j, 2], body)
    now = m[:, P.PICK]
    d = turn(-now[:, :, None, 2], place - now[:, :, None, :2])
    d = np.where((z >= 0)[..., None], d, 0.0)
    with_old = z >= 0
    assert abs(d[with_old] - v["where"][with_old]).max() < 0.002
    u = np.linalg.norm(d, axis=-1, keepdims=True)
    return np.concatenate([d / u.clip(min=1e-6), np.log1p(u) / 3], -1).reshape(len(x), len(P.PICK), 18)


def read(arm, g, j, old):
    with np.load(P.OUT / f"inner2/{g}-{j}.npz") as x:
        if arm == "both":
            return np.concatenate([x["sketch"], old["belief"]], -1)
        return x[arm]


def collect():
    stats = []
    cases = []
    for g in P.GROUPS:
        for j in range(24):
            with np.load(P.OUT / f"inner2/{g}-{j}.npz") as x:
                stats.append(json.loads(str(x["summary"])))
            with np.load(P.OUT / f"native2/{g}-{j}.npz") as x:
                cases.append(json.loads(str(x["summary"])))
    z = dict(
        replay_max=max(a["replay"] for a in stats),
        truncated_check_count=sum("stop_gap" in a for a in stats),
        truncated_max=max(a.get("stop_gap", 0.0) for a in stats),
        shifts=cases[:2],
        median_recall_change=float(np.median([a["recall_difference"] for a in cases])),
    )
    with (Path(__file__).parent / "inert.json").open("w") as f:
        json.dump(z, f, indent=1)
        f.write("\n")
    print(z)


def summary():
    # Only these tasks use a separate sensory control.
    dev = np.concatenate([positive(g) for g in (2, 3, 4, 5)])
    pos = np.zeros((len(P.SEEDS), len(dev), len(P.PICK), 82))
    pos[..., 48:66] = dev
    np.savez(P.OUT / "read2-ceiling.npz", pred=pos)
    collect()
    d = summarize(2, ["phase", "sketch", "both", "stored", "ceiling"])
    for k, q in d["results"].items():
        if k.startswith(("wall", "distance", "angle")):
            for mode in ("ceiling", "stored"):
                del q[mode]
        elif k.startswith("unseen"):
            del q["ceiling"]
    for mode in ("ceiling", "stored"):
        del d["AUC"][mode]
    d["only_object_controls"] = ["stored", "ceiling"]
    f = Path(__file__).parent / "native2_plus.json"
    f.write_text(json.dumps(d, indent=1, default=float, allow_nan=False) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "report":
        summary()
    else:
        P.run(2, sys.argv[1:], extra=read)
