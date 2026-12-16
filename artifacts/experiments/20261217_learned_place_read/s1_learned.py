"""AP1 world 1's full S1 with the learned retrieval among views of one place (readscore.py), coefficients from fit.py.

Everything else is world 1's canonical S1 (published eye, seeds, panels), so its results.json
(artifacts/saccade_ap1/p1_world1/s1/results.json) is the paired reference. Patches, all stated:
- the place read: readscore.route / chunk / stream_read; the two coefficients as a non-persistent buffer (outside the
  checkpoint's state dict), fixed;
- `train.validate_resume` takes the digests of saccade/model.py and saccade/predictive_eye.py from the checkpoint:
  since it, model.py differs by 3434edcd's bit-identical route only (as in 20261216_s1_dissection/s1_uniform.py) and
  predictive_eye.py by 33054f64's release rule, which S1 does not run (as in 20261216_eye_finetune/finetune.py).

    .venv/bin/python -m artifacts.experiments.20261217_learned_place_read.s1_learned
"""

import os

os.environ.setdefault("MAMBA_DETERMINISTIC", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
from pathlib import Path

import torch

from saccade import model as M, train as T
from saccade.eval import s1 as S1

from . import readscore as R

HERE = Path(__file__).resolve().parent
CKPT = T.ROOT / "artifacts/saccade_ap1/p1_world1/ckpt_10.pt"
OUT = HERE / "run/s1/results.json"
_validate, _init = T.validate_resume, M.PlaceMemory.__init__


def validate(ck, cfg, world_seed, provenance):
    saved = ck["provenance"]["source_sha256"]
    digest = dict(provenance["source_sha256"], **{k: saved[k] for k in ("saccade/model.py", "saccade/predictive_eye.py")})
    return _validate(ck, cfg, world_seed, dict(provenance, source_sha256=digest))


def main():
    coef = torch.load(HERE / "run/coef.pt")["coef"].float()
    print("retrieval coefficients (match, log age):", coef.tolist(), flush=True)

    def init(self, cfg):
        _init(self, cfg)
        self.register_buffer("retrieval", coef.clone(), persistent=False)

    M.PlaceMemory.__init__ = init
    M.PlaceMemory.route, M.PlaceMemory.chunk, M.PlaceStream.read = R.route, R.chunk, R.stream_read
    T.validate_resume = validate
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sys.argv = ["s1", str(CKPT), str(OUT)]
    S1.main()


if __name__ == "__main__":
    main()
