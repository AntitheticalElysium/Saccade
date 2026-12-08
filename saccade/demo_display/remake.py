"""The corpus's renderer, driven by dreamed states (remake.js): the display looks exactly like the frames Saccade
learned from. The pinned checkout and the collector's Playwright are reused; their paths can be overridden with
PACMAN_GAME / PACMAN_TOOLS."""
import base64
import json
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "saccade-pacman"
MANIFEST = HERE.parents[1] / "artifacts" / "pacman_v2" / "manifest.json"


class Remake:
    def __init__(self, level, high):
        env = {**os.environ, "PACMAN_GAME": os.environ.get("PACMAN_GAME", str(CACHE / "game")),
               "PACMAN_TOOLS": os.environ.get("PACMAN_TOOLS", str(CACHE / "tools"))}
        pinned = json.loads(MANIFEST.read_text())["remake_commit"]
        found = subprocess.run(["git", "-C", env["PACMAN_GAME"], "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if found != pinned:
            raise ValueError(f"The remake checkout is at {found or 'nothing'}, the corpus at {pinned}")
        self.proc = subprocess.Popen(["node", str(HERE / "remake.js")], env=env, text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        sites, self.level, tiles = self._ask({"start": [level, high]})
        if sites != 244 or self.level != level:
            raise ValueError(f"Unexpected map: {sites} pellet sites, level {self.level}")
        self.tiles = tiles

    def _ask(self, msg):
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("The remake renderer exited")
        return line if "phase" in msg else json.loads(line)

    def draw(self, scene) -> np.ndarray:
        """One state (scene.Scene.state) -> the 288 x 224 RGB arcade screen."""
        return np.frombuffer(base64.b64decode(self._ask(scene)), np.uint8).reshape(288, 224, 3)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(10)
