"""Burn in the actual Mamba states before each 96-frame context. Frozen CPU reference, real fixation tapes."""

from .base import C, A, np, OUT, output, torch
from .lifetime import boot


@torch.no_grad()
def main():
    d = C.Data()
    x = A.load_parts("dream", 24)
    m, _, _ = C.make()
    ep = x["ids"]
    off = x["offset"]
    all_b = m.belief.initial(len(ep), "cpu")
    for j, ix in enumerate(np.argsort(off).reshape(-1, 8)):
        carry, _ = boot(m, d, ep[ix], off[ix])
        for a, b in zip(all_b, carry):
            for field in a.__dataclass_fields__:
                getattr(a, field)[ix] = getattr(b, field).float()
        if j % 6 == 0:
            output(j)
    torch.save(
        dict(ep=ep.tolist(), carry=[{f: getattr(v, f) for f in v.__dataclass_fields__} for v in all_b]),
        OUT / "older.pt",
    )


if __name__ == "__main__":
    main()
