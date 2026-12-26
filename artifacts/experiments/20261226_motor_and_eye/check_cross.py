"""Independent comparison on one scene with the earlier all-crop pilot path."""

import sys, json
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent / "20261226_memory_review"))
from maze_cpu import torch, net, DATA, np

sys.path.insert(0, str(D))
import surgery as S
import handoff as H
import labels as L
from stream import Motor
from choose import choose

H.dev = L.dev = torch.device("cpu")


@torch.no_grad()
def verify():
    m, cfg, w = net(2)
    m.denoiser.record_read.register_forward_pre_hook(lambda m, x: (x[0].float(),))
    mo = Motor(cfg, sum(w.fields.moments.values()), "parallel").eval().requires_grad_(False)
    mo.load_state_dict(w.motor.state_dict())
    mo.entries = w.motor.entries
    assert mo.entries == 8192
    for q in mo.asks.values():
        q.back.register_forward_pre_hook(lambda m, x: (x[0].float(),))
    z = np.load(D.parent / "20261226_memory_review" / "maze_metadata.npz")
    i = 0
    g, j = int(z["g"][i]), int(z["j"][i])
    e = DATA.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    cases = choose(i)[:1]
    event = cases[0]
    env = L.observation(m, cfg, e, 0, cases)
    recorded = np.load(D / "run" / f"eye_0_{event[0]}_{event[1]}.npz")
    packet = H.condition(m, cfg, env, 0, event, e, mo, True)
    a = S.test(mo, w.fields, packet)
    result = dict(
        exactness=a["matched"].tolist(),
        prior=float(np.abs(a["raw"][:, 0, 0] - recorded["guess"]).max()),
        current=float(np.abs(a["raw"][:, 5, :49] - recorded["command"][[0, 1], [0, 1], :49]).max()),
    )
    del packet
    packet = H.condition(m, cfg, env, 0, event, e, mo)
    b, info = H.one(mo, w.fields, packet, True)
    result.update(handoff=float(np.abs(b.numpy() - recorded["command"]).max()), control=info.tolist())
    assert max(result[k] for k in ["prior", "current", "handoff"]) < 0.002, result
    print(result)
    (D / "cross_check.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    verify()
