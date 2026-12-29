"""The last AP1's final agent (Codex, 20261227_ap1_shared) as canonical Saccade reads it: Mamba's one round under the rounds' names, and today's configuration with that one round.

    python convert.py OUT.pt"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import torch
from saccade import train as TR
from parity import CKPT, name

if __name__ == "__main__":
    ck, cfg = torch.load(CKPT, weights_only=False, map_location="cpu", mmap=True), TR.load_cfg()
    cfg["memory"]["asking"]["mamba"]["layers"] = [3]
    keep = {k: ck[k] for k in ("world_seed", "state", "provenance", "fixation_controller")}
    torch.save({**keep, "cfg": cfg, "model": {name(k): v.clone() for k, v in ck["model"].items()}}, sys.argv[1])
