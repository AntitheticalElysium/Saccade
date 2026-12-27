"""Use the same guarded device protocol for camera-only matched tests."""

from pathlib import Path
import runpy
import sys
import quiet

if __name__ == "__main__":
    quiet.start()
    d = Path(__file__).resolve().parent.parent / "20261228_sensed_place"
    sys.path.insert(0, str(d))
    runpy.run_path(str(d / "matched.py"), run_name="__main__")
