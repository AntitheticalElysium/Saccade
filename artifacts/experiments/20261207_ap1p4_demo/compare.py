"""Render identical saved dreams through the raw and causal readouts."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch

from .play import Display, load_reader
from .temporal import REFIT, RUN, OnlineReader

R = importlib.import_module("artifacts.experiments.20261207_ap1p4_2500.render")


def scene_panel(run, mode, segment, adapter, remake):
    reader = load_reader(run / "reader.pt")
    reader_mode = OnlineReader(reader, adapter) if adapter else None
    report = json.loads((run / f"{mode}.json").read_text())
    spec = report["rows"][segment]
    assert report["checkpoint_sha256"] == reader.world_sha256
    display = Display(reader, remake, spec["level"], reader_mode)
    with np.load(run / f"{mode}-{segment}.npz") as data:
        display.reset(SimpleNamespace(score=spec["initial_score"], initial_tokens=torch.from_numpy(data["initial"])))
        frames = [display.pixels(False)]
        for tokens, reward in zip(data["periphery"], data["rewards"]):
            display.render(torch.from_numpy(tokens), reward)
            frames.append(display.pixels(False))
        return data["keys"], frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--label", default="step2500")
    p.add_argument("--mode", choices=("uniform", "eye20"), default="eye20")
    p.add_argument("--segments", type=int, nargs="+", default=[0, 3])
    p.add_argument("--adapter", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    adapter = a.adapter or RUN / f"{a.label}-causal.pt"
    remake = R.Remake(1, 0)
    output = RUN / f"{a.mode}-{adapter.stem}-comparison.mp4"
    pipe = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-threads", "1", "-filter_threads", "1",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "456x340", "-r", "10", "-i", "pipe:",
                             "-vf", "scale=912:680:flags=neighbor", "-c:v", "libx264", "-threads", "1",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)], stdin=subprocess.PIPE)
    spacer = np.full((340, 8, 3), (20, 28, 40), np.uint8)
    names = ("Release", "Up", "Left", "Down", "Right")
    try:
        for i in a.segments:
            bundle = REFIT.HERE / "run" / a.label
            panels = [scene_panel(bundle, a.mode, i, fitting, remake) for fitting in (None, adapter)]
            keys, raw = panels[0]
            other, causal = panels[1]
            np.testing.assert_array_equal(keys, other)
            for t, (scene1, scene2) in enumerate(zip(raw, causal, strict=True)):
                footer = "Real starting frame" if not t else f"Start {i+1}   Key {names[keys[t-1]]}"
                l = R.compose(scene1, "Frame reader", "Same frozen dream", footer, False)
                r = R.compose(scene2, "Causal reader", "Current + 3 earlier frames", footer, False)
                pipe.stdin.write(np.concatenate((l, spacer, r), axis=1).tobytes())
    finally:
        pipe.stdin.close()
        code = pipe.wait()
        remake.close()
    if code:
        raise RuntimeError(f"Encoder exited with {code}")
    print(output)


if __name__ == "__main__":
    main()
