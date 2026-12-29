"""All runtime changes are private to this experimental interpreter."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE / "run"
OLD = HERE.parent / "20261229_spatial_learning"
RUN.mkdir(exist_ok=True)
sys.path.insert(0, str(OLD))
import base29 as D
from base29 import M, SP, TR, torch, np, GPU, sha, replacement
from sharing29 import check
import core29 as C
import belief29 as B
import frame29 as F
import evaluate29 as E
import read29 as R
import training29 as T

assert Path(C.__file__).resolve().parent == OLD


def save(name, data, where=HERE):
    D.save(name, data, where)
