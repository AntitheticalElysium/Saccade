"""Pack real inputs once as read-only-on-use arrays. Raw timestamps and labels stay out of motor inputs."""

from .common import OUT, np, torch, guard, log
import time

SIZES = {"train": 240, "val": 48, "dev": 96}


def base(role, name):
    return OUT / f"{role}_{name}.npy"


def pack(role):
    count = SIZES[role]
    for j in range(0, count, 2):
        path = OUT / f"{role}{j:03d}.npz"
        while not path.exists():
            time.sleep(6)
        if (OUT / (path.stem + ".ok")).exists():
            continue
        guard()
        with np.load(path) as z:
            for key in z.files:
                v = z[key]
                name = base(role, key)
                mem = np.lib.format.open_memmap(
                    name, mode="r+" if name.exists() else "w+", dtype=v.dtype, shape=(count, *v.shape[1:])
                )
                mem[j : j + 2] = v
                del mem
        (OUT / (path.stem + ".ok")).touch()
        if j % 32 == 0:
            log("packed", role, j)


def read(role, limit=None):
    n = SIZES[role] if limit is None else limit
    assert all((OUT / f"{role}{j:03d}.ok").exists() for j in range(0, n, 2))
    arrays = {
        p.stem[len(role) + 1 :]: torch.from_numpy(np.load(p, mmap_mode="c")[:n])
        for p in OUT.glob(role + "_*.npy")
    }
    assert len(np.unique(arrays["e"])) == n
    data = {k: v.flatten(0, 1) for k, v in arrays.items() if k != "e"}
    data["episode"] = arrays["e"].repeat_interleave(128)
    data["ts"] = torch.arange(128).repeat(n)
    data["actions"] = torch.nn.functional.pad(arrays["target"], (0, 7)).unfold(1, 8, 1).flatten(0, 1)
    data["mask"] = torch.nn.functional.pad(arrays["expert"], (0, 7)).unfold(1, 8, 1).flatten(0, 1)
    return data


if __name__ == "__main__":
    import sys

    for role in sys.argv[1:]:
        pack(role)
