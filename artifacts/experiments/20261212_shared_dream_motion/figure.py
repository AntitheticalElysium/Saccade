"""Show a prespecified real alternative future and actual decoder outputs on the same path."""

import matplotlib

matplotlib.use("Agg")
import json

import matplotlib.pyplot as plt
import numpy as np

from .common import HERE, OUT


def main():
    c = json.load(open(OUT / "selected.json"))["candidate"]
    with np.load(OUT / "example.npz") as z:
        cols = [
            ("original", "Original tape"),
            ("true", "Engine fork"),
            ("ridge_none", "Native ridge"),
            ("ridge_" + c, "Conditioned ridge"),
            ("mub_min_" + c, "Conditioned compact"),
        ]
        fig, ax = plt.subplots(3, len(cols), figsize=(9, 4.7), layout="constrained")
        for row, h in enumerate((0, 7, 15)):
            for col, (key, title) in enumerate(cols):
                img = z[key + "_" + str(h)].reshape(7, 9, 7, 7, 3).transpose(0, 2, 1, 3, 4).reshape(49, 63, 3)
                ax[row, col].imshow(np.clip(img * 0.5 + 0.5, 0, 1), interpolation="nearest")
                ax[row, col].set_xticks([])
                ax[row, col].set_yticks([])
                if row == 0:
                    ax[row, col].set_title(title, fontsize=10)
                if col == 0:
                    ax[row, col].set_ylabel(f"Step {h + 1}", fontsize=10)
                for sp in ax[row, col].spines.values():
                    sp.set_visible(False)
        fig.suptitle("Each world receives the engine fork’s commands and displacement", fontsize=13)
        fig.savefig(HERE / "engine_comparison.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
