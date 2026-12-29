"""Read-only provenance, imports and integration points before using the card."""

from base import torch, TR, DIR, BASE, WORLD
from variants import install
from timing import Trial
import json
import measurements


def main():
    cfg = TR.load_cfg()
    fp = TR.run_provenance(cfg)
    out = dict(world=WORLD, base=fp, checkpoints=[])
    for k in [1, 2]:
        p = BASE / f"ckpt_{k:02d}.pt"
        ck = torch.load(p, weights_only=False, map_location="cpu", mmap=True)
        TR.validate_resume(ck, cfg, 1, fp)
        print(WORLD, k, ck["state"], ck["fixation_controller"]["served_version"])
        out["checkpoints"].append(
            dict(id=k, age=ck["state"]["update"], served=ck["fixation_controller"]["served_version"], size=p.stat().st_size)
        )
    h = TR.Controller.load_state.__globals__["TRACE"]
    assert h.itemsize > 0
    if WORLD == "maze":
        out["teacher_sha256"] = TR.file_sha256(TR.WA.FACTS)
    for tag in [
        "base",
        "pack+panels+taps+dual+reuse+points+stat+bmm+merge+rng+lazy",
        "taps+unified+rot+stat+adam+bmm",
        "compact+points+rot+reuse+warp",
    ]:
        t = Trial.__new__(Trial)
        t.mode = tag
        with install(tag):
            t.trainer()
        assert not torch.cuda.is_initialized()
    assert measurements.install_batch()
    (DIR / f"inputs_{WORLD}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
