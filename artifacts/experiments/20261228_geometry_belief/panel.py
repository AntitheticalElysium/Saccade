"""Lock an identity-only intervention. Choose one exchange per maze solely from available support."""

from survey import OUT, PICK
import numpy as np
import json
from pathlib import Path


def panels():
    cases = {}
    counts = []
    for g in (2, 3, 4, 5):
        z = np.load(OUT / f"survey{g}.npz")
        for b in range(24):
            pos = z["where"][b]
            e = pos / np.linalg.norm(pos, axis=-1, keepdims=True).clip(min=1e-6)
            mask = (z["when"][b] >= 65) & (z["noticed"][b] < 1500) & (z["goal"][b, :, None] != np.arange(6))
            goal = z["requested"][b]
            rgb = z["all_counts"][b]
            opts = []
            for i, j in zip(*np.triu_indices(6, k=1)):
                pair = mask[:, i] & mask[:, j] & ((e[:, i] * e[:, j]).sum(-1) < 0.5)
                if not pair.any():
                    continue
                active = (goal == i) | (goal == j)
                unasked = active.cumsum()[PICK] == 0
                ago = np.arange(len(goal)) - np.maximum.accumulate(
                    np.where(active, np.arange(len(goal)), -3000)
                )
                recent = ago[PICK] >= 65
                # A counterfactual can be both entirely consistent with the task and invisible now.
                opts.append(
                    (
                        (int((pair & unasked).sum()), int((pair & recent).sum()), int(pair.sum()), -i, -j),
                        i,
                        j,
                        pair,
                        recent,
                        unasked,
                    )
                )
            if not opts:
                continue
            sample, i, j, pair, recent, unasked = max(opts, key=lambda opt: opt[0])
            assert (rgb[PICK[pair], i] == 0).all() and (rgb[PICK[pair], j] == 0).all()
            counts.append(sample[:3])
            cases[f"{g}-{b}"] = dict(
                group=g,
                slot=b,
                i=int(i),
                j=int(j),
                indices=np.flatnonzero(pair).tolist(),
                never=unasked[pair].tolist(),
                inactive=recent[pair].tolist(),
                tmax=int(PICK[pair][-1]),
            )
    counts = np.array(counts)
    return cases, dict(
        never_referenced=int(counts[:, 0].sum()),
        absent_prompt_65=int(counts[:, 1].sum()),
        all=int(counts[:, 2].sum()),
        worlds=(counts > 0).sum(0).tolist(),
    )


if __name__ == "__main__":
    panel, n = panels()
    print(n)
    (Path(__file__).parent / "counterfactual.json").write_text(
        json.dumps(dict(cases=panel, n=n), indent=1) + "\n"
    )
