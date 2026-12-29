"""Independent CPU smoke of the target extraction, including the real two predictive scores."""

from pathlib import Path
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "20261226_memory_review"))
from maze_cpu import torch, np, net, DATA, note
import labels as L
from choose import choose

Z = np.load(D.parent / "20261226_memory_review" / "maze_metadata.npz")
L.dev = torch.device("cpu")


@torch.no_grad()
def run():
    m, cfg, w = net(2)
    m.denoiser.record_read.register_forward_pre_hook(lambda m, x: (x[0].float(),))
    i = 0
    g, j = int(Z["g"][i]), int(Z["j"][i])
    e = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    events = choose(0)[:1]
    item = events[0]
    obj = L.observation(m, cfg, e, 0, events)
    note("loaded")
    v = L.site(m, cfg, w, e, obj, 0, item, True)
    u = np.load(D / "run" / f"eye_0_{item[0]}_{item[1]}.npz")
    full = u["command"][[0, 1], [0, 1], :49].astype(float)
    odds = full - np.logaddexp.reduce(full, -1, keepdims=True)
    expected = odds[np.arange(2), :, u["teach"].astype(int)]
    checks = {}
    for k, a, b in [
        ("features", u["features"], v["features"]),
        ("motor", expected, v["score"]),
        ("reward", u["reward"][:, :49].sum(-1), v["target"][:, :, 0]),
    ]:
        checks[k] = float(np.abs(a - b).max())
    checks["tape"] = v["checks"].tolist()
    note(checks)
    assert max(checks[n] for n in ("features", "motor", "reward")) < 0.003
    import json

    (D / "labels_cpu.json").write_text(json.dumps(checks, indent=1) + "\n")


if __name__ == "__main__":
    run()
