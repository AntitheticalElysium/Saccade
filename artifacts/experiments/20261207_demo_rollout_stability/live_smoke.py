"""Exercise the real viewer event loop with its recorded test input sequence."""
import importlib
from unittest.mock import patch

from . import viewer

GPU = importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.gpu_display_check")


if __name__ == "__main__":
    with patch.object(GPU.play,"Loop",GPU.ScriptedLoop):
        viewer.main()
