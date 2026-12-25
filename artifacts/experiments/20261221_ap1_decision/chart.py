from pathlib import Path
import json
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent
ink = "#172f45"
green = "#137962"
blue = "#3a58a9"
amber = "#a64c25"
grey = "#5f7181"
line = "#dee5eb"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "xtick.color": grey,
        "ytick.color": ink,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
    }
)


def read(n):
    return json.loads((R / (n + ".json")).read_text())


def plot():
    f = plt.figure(figsize=(12, 5.8), facecolor="white")
    f.text(0.042, 0.905, "What does a past encounter add to the next forecast?", fontsize=18, weight="bold")
    f.text(
        0.042,
        0.842,
        "AP1 persistent Classic   /   real histories   /   96 held-out worlds per panel   /   three forecast-reader fits",
        fontsize=10.5,
        color=grey,
    )
    a = f.add_axes([0.258, 0.239, 0.651, 0.465])
    rows = [
        ("Same history, no read", "output", "all-none_joint", green),
        ("Prior lives withheld", "output", "all-cut_joint", green),
        ("Earlier outcomes scrambled", "binding_output", "break", blue),
        ("Uniform pooling", "output", "all-pooled_joint", blue),
        ("No read, transfer worlds", "other_output", "all-none_joint", green),
    ]
    a.set_ylim(len(rows) - 0.48, -0.54)
    a.set_xlim(-0.0005, 0.0248)
    a.axvline(0, color=grey, lw=1)
    a.set_yticks(range(len(rows)), [r[0] for r in rows], size=10)
    a.set_xticks([0, 0.005, 0.01, 0.015, 0.02], ["0", "0.005", "0.010", "0.015", "0.020"])
    a.tick_params(length=0, pad=9)
    a.set_axisbelow(True)
    a.grid(axis="x", color=line)
    a.axhline(3.5, lw=1, color=line)
    for j, (_, n, k, c) in enumerate(rows):
        d = read(n)[k]["all"]
        p = d["mean"]
        lo, hi = d["interval"]
        a.plot([lo, hi], [j, j], lw=2.4, color=c, solid_capstyle="round")
        a.scatter(p, j, s=82, c=c, edgecolor="white", lw=1, zorder=3)
        a.text(0.0247, j, f"+{p:.5f}", va="center", ha="right", fontsize=10, weight="bold", color=c)
    f.text(0.043, 0.748, "Comparison", size=11, weight="bold")
    f.text(0.262, 0.748, "Gain in joint log score, nats per transition", size=11, weight="bold")
    f.text(
        0.043,
        0.104,
        "Each row compares the learned forecast read with the indicated control. Positive values favor the read.",
        size=10,
        color=grey,
    )
    f.text(
        0.043,
        0.057,
        "Intervals use 97.5% paired resampling by world. The transfer worlds have fixed damage and clocks. No gameplay is scored here.",
        size=9.6,
        color=grey,
    )
    f.savefig(R / "forecast.png", dpi=137)


if __name__ == "__main__":
    plot()
