"""Compare scratch initialization in independent imports. Compare weights and buffers separately."""

import sys
import os
import subprocess
import json
import hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
PATHS = {
    "old": "20261222_maze_3d",
    "pilot": "20261225_grown_together/arm/maze",
    "staged": "20261227_ap16_mazes/arm/maze",
}


def read(key):
    path = (H.parent / PATHS[key]).resolve()
    sys.path.insert(0, str(path))
    from saccade import model as M, train as TR
    import torch

    assert Path(M.__file__).parent == path / "saccade"

    def digest(x):
        return hashlib.sha256(
            x.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    torch.manual_seed(1)
    m = M.M0(TR.load_cfg())
    rng = digest(torch.get_rng_state())
    assert not torch.cuda.is_initialized()
    result = dict(
        serialized={k: [tuple(t.shape), digest(t)] for k, t in m.state_dict().items()},
        params={k: [tuple(t.shape), digest(t)] for k, t in m.named_parameters()},
        buffers={k: [tuple(t.shape), digest(t)] for k, t in m.named_buffers()},
        rng=rng,
        size=sum(t.numel() for t in m.parameters()),
    )
    (H / "run" / (key + "_initial.json")).write_text(json.dumps(result))


def main():
    models = {}
    for role in PATHS:
        subprocess.run([sys.executable, "-P", __file__, role], check=True)
        models[role] = json.loads((H / "run" / (role + "_initial.json")).read_text())
    table = {}
    for k in ("old", "pilot"):
        left, right = models[k], models["staged"]
        r = table[k] = dict(
            parameters=[left["size"], right["size"]], same_final_cpu_rng=left["rng"] == right["rng"]
        )
        for f in ("params", "buffers", "serialized"):
            a, b = left[f], right[f]
            both = {s for s in a.keys() & b.keys() if a[s][0] == b[s][0]}
            differ = sorted(s for s in both if a[s][1] != b[s][1])
            r[f] = dict(
                count=len(both),
                mismatch=differ,
                identical=len(both) - len(differ),
                not_comparable=sorted(set(b) - both),
            )
            print(k, f, len(both), len(differ), differ[:4], r["parameters"], r["same_final_cpu_rng"])
    (H / "initial.json").write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    read(sys.argv[1]) if len(sys.argv) > 1 else main()
