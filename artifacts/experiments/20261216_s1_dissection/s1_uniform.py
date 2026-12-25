"""AP1 world 1's full S1 with the eye held uniform (proposed; run only after review).

Claim under test: AP1's S1 differences from P1.5 and P1.6 that read the HUD through the glimpse or score crops (HUD
from the current percept, glimpse likelihood, the classifier, the belief's late-game probes) come from the world.
Competing: they come from the look policy. Version 4 replays history with the published eye (10.8% HUD looks); version
3 replays it with seeded uniform looks. Separating control: the same S1 on the same checkpoint with version 3's look
policy. Every place, movement and fork panel is also re-measured under uniform looks.

Two patches, both stated:
- `ap1.validate_eye` returns 0, which is Evaluation's own "uniform_no_release" path. History uses the seeded
  uniform looks (s1.encode without an eye tape), and generation samples looks uniformly.
- `train.validate_resume` takes saccade/model.py's digest from the checkpoint. Since 3434edcd that file differs only
  by the bit-identical route (20261216_s1_replay_speed); every other identity check is unchanged.

Run on a free GPU (about an hour):  .venv/bin/python -m artifacts.experiments.20261216_s1_dissection.s1_uniform
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys

from saccade import train as T
from saccade.eval import ap1, s1 as S1

CKPT = T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt"
OUT = T.ROOT / "artifacts/experiments/20261216_s1_dissection/run/s1_uniform/results.json"
_validate = T.validate_resume


def validate(ck, cfg, world_seed, provenance):
    digest = dict(provenance["source_sha256"], **{"saccade/model.py": ck["provenance"]["source_sha256"]["saccade/model.py"]})
    return _validate(ck, cfg, world_seed, dict(provenance, source_sha256=digest))


def main():
    ap1.validate_eye = lambda ck: 0
    T.validate_resume = validate
    sys.argv = ["s1", str(CKPT), str(OUT)]
    S1.main()


if __name__ == "__main__":
    main()
