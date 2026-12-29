"""AP1.6, read only. Import first. The experimental patches live only in the invoking process."""

import hashlib, sys, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
G = HERE.parent / "20261228_geometry_belief"
APP = HERE.parent / "20261228_aw16_motor"
W = HERE.parent / "20261227_ap16_mazes"
RUN = HERE / "run"
RUN.mkdir(exist_ok=True)
sys.path.insert(0, str(APP))
import aw16 as A
from aw16 import M, SP, D, TR, torch
import numpy as np
import live
from variants import replacement

HERE_ROOT = HERE.parents[2]
CK = HERE_ROOT / "artifacts/saccade_ap16_maze/p1_world1/ckpt_10.pt"
SHA = "cd72c601da43802fda775b09b9d99de08503f623c98c86d6390b060f839e73e5"
assert Path(M.__file__).resolve().parent == W / "arm/maze/saccade"
assert Path(live.__file__).resolve().parent == APP
GPU = torch.cuda.is_available()
if GPU:
    assert os.environ.get("SACCADE_SPACE_DEV") == "isolated"
else:
    import processor

    torch.set_num_threads(1)
sys.path.extend([str(G), str(HERE.parent / "20261228_sensed_place")])


def save(name, data, where=HERE):
    p = where / (name + ".json")
    q = p.with_suffix(".part")
    q.write_text(json.dumps(data, indent=1, allow_nan=False, default=lambda a: a.tolist()) + chr(10))
    q.replace(p)


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_ck():
    assert sha(CK) == SHA
    ck = torch.load(CK, map_location="cpu", mmap=True, weights_only=False)
    assert ck["state"]["update"] == 15625 and ck["state"]["frames"] == 25600000
    assert ck["cfg"] == A.mark(A.configuration()) and "motor" not in ck
    source = ck["provenance"]
    assert sha("artifacts/maze_v2/manifest.json") == source["manifest_sha256"]["artifacts/maze_v2"]
    for k in ("train.py", "model.py", "asking.py", "m0.yaml", "space.py", "data.py"):
        p = W / "arm/maze/saccade" / k
        assert sha(p) == source["source_sha256"][str(p.relative_to(HERE_ROOT))]
    assert ck["fixation_controller"]["served_version"] == 6021
    return ck


def world(device="cpu", seed=36):
    ck = read_ck()
    cfg = ck["cfg"]
    torch.manual_seed(seed)
    net = M.M0(cfg)
    net.load_state_dict(ck["model"])
    net = net.to(device).eval().requires_grad_(False)
    net.denoiser.place.fields.watching = False
    return net, cfg, ck


def record(g, j):
    assert g in (0, 1, 2, 3, 4, 5) or 10 <= g < 142
    ep = D.Episode("artifacts/maze_v2", g, j, 1000, f"maze-v2:{g}:{j}")
    raw = D.episode_fields(ep)
    assert raw["episode_id"] == ep.key and raw["split"] == (
        "dev"
        if g in (2, 3, 4, 5)
        else "monitor"
        if g < 2
        else "train"
        if g < 130
        else "turns"
        if g < 132
        else "probe"
    )
    fix = D.fixation_prior(np.random.default_rng([831, g, j]), (1001,))
    lines = [(0, 1, t, int(u), int(v)) for t, (u, v) in enumerate(fix)]
    return TR.tensors(D.gather([ep], [lines], None), "cpu")
