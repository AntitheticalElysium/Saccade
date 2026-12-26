"""Small read-only numpy adapter for the repo's plain tensor archives. No imports from running experiments.
Only supports the indicated value containers and tensor rebuild operation. All files are local audit inputs.
"""

import collections, io, pickle, zipfile
import numpy as np
from pathlib import Path

TYPES = dict(Float="f4", Double="f8", Long="i8", Int="i4", Short="i2", Char="i1", Byte="u1", Half="f2", Bool="?")


class Values(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage") and name[:-7] in TYPES:
            return np.dtype(TYPES[name[:-7]])
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return self.tensor
        raise TypeError((module, name))

    def persistent_load(self, x):
        form, kind, k, dev, n = x
        assert form == "storage" and isinstance(kind, np.dtype) and k.isnumeric() and dev in ("cpu","cuda:0")
        return (kind, k, n)

    def tensor(self, store, offset, shape, strides, grad, hook, meta=None):
        kind, k, n = store
        if self.keep is not None and not self.keep(k, shape):
            return None
        if k not in self.buffers:
            data = self.z.read(self.root + "data/" + k)
            assert len(data) == n * kind.itemsize
            self.buffers[k] = data
        return np.ndarray(
            shape,
            dtype=kind,
            buffer=self.buffers[k],
            offset=int(offset) * kind.itemsize,
            strides=tuple(s * kind.itemsize for s in strides),
        )


def read(path, keep=None):
    with zipfile.ZipFile(path) as z:
        prefix = next(n[:-8] for n in z.namelist() if n.endswith("/data.pkl"))
        p = Values(io.BytesIO(z.read(prefix + "data.pkl")))
        p.z = z
        p.buffers = {}
        p.root = prefix
        p.keep = keep
        return p.load()


BASE = Path.home() / ".cache/saccade_runs"
if __name__ == "__main__":
    for path in (
        "20261224_maze_motor/first/official-9.pt",
        "20261225_one_recall/askers-maze-judge.pt",
        "20261225_grown_together/eye-craftax.pt",
        "20261225_grown_together/fields-maze-motor-0.pt",
        "20261225_recall_panel/panel-maze-trained-judge-displaced-rare.pt",
    ):
        z = read(BASE / path)
        print(path, type(z), len(z))
        if isinstance(z, list):
            print(z[0].keys())
        else:
            print([(k, getattr(z[k], "shape", type(z[k]))) for k in list(z)[:8]])
        del z
