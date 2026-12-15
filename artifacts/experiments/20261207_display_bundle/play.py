"""Play AP1-P4 (or its fine-tune) in the demo display: artifacts.pacman_display's own entry point, unchanged, with the v4
arm's dream law and loader (20261206_ap1_pacman_v4/session.py: the denoiser's capped record; saccade's load_world
refuses v4) and this arm's reader bundle for that checkpoint (bundle.py). The reader stays bound to the checkpoint's
SHA-256. Looks are uniform: the learned eye's dream driver is not built yet.
.venv/bin/python -m artifacts.experiments.20261207_display_bundle.play --checkpoint CKPT --reader run/<name>/display_ghosts.pt
    [--device cuda] [--episode E] [--prefix P] [--record out.mp4] [--headless N]"""
import importlib

from saccade import train as T

DM = importlib.import_module("artifacts.pacman_display.__main__")
S = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.session")


def load(path, device, expected_digest=None):
    if expected_digest is not None and T.file_sha256(path) != expected_digest:
        raise ValueError("The state reader was fitted to a different checkpoint")
    return S.load(path, device)


if __name__ == "__main__":
    DM.load_world, DM.WorldSession = load, S.Session
    DM.main()
