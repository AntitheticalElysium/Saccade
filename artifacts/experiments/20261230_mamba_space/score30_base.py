from pathlib import Path
import sys, hashlib

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "20261229_spatial_learning"
sys.path.append(str(OLD))
from score29 import digest as sha, write as _write


def write(name, data):
    _write(name, data, HERE)
