"""Reuse only the measured, detached input computation. No existing experiment files are changed."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "20261220_layer_look"))
import tape


def main():
    tape.ROOT = ROOT
    tape.RUN = ROOT / "run"
    tape.torch.set_num_threads(3)
    m, ck = tape.world()
    print("source", ck["state"], ck["fixation_controller"]["served_version"])
    split = tape.D.load_split(m.cfg)
    for role in ["train", "dev"]:
        if not (ROOT / f"capture_{role}.json").is_file() or not tape.path(role, "kv").exists():
            tape.build(role, m, split[role], False)


if __name__ == "__main__":
    main()
