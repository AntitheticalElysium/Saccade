"""Data-only chart from paired diagnostic outputs. No hand-entered score values."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).parent


def read(k):
    return json.loads((HERE / (k + ".json")).read_text())


def main():
    real = read("transfer")
    remote = read("prospective")["comparison"]
    broad = read("broad")["rows"]
    second = read("rep_dreams")["historical"]
    after = read("mixed_dreams")["historical"]
    motor = read("natural_motor")["results"]
    ink = "#162e43"
    muted = "#526c7d"
    teal = "#027a70"
    gold = "#be5b2a"
    grey = "#869eb1"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": ink,
        }
    )
    f = plt.figure(figsize=(14.4, 9), facecolor="white")
    f.text(0.043, 0.945, "What does AP1 know before acting?", fontsize=23, fontweight="bold")
    f.text(
        0.043,
        0.902,
        "Frozen Craftax world 1   /   Separate readouts   /   Real simulator branches and 15-step dreams",
        fontsize=12,
        color=muted,
    )

    def pane(x, y, title, subtitle, labels, values, colors):
        f.text(x, y, title, fontsize=14, fontweight="bold")
        f.text(x, y - 0.035, subtitle, fontsize=10.1, color=muted)
        ax = f.add_axes([x + 0.167, y - 0.275, 0.24, 0.208])
        ax.set_xlim(0, 1.205)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_yticks(range(len(labels)), labels[::-1], fontsize=10.1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color="#e0e8ed", lw=1, zorder=-2)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        for i, (v, c) in enumerate(zip(values[::-1], colors[::-1])):
            ax.barh(i, v, color=c, height=0.54, zorder=2)
            ax.text(
                v + 0.024,
                i,
                f"{100 * v:.1f}%" if v < 0.998 else f"{100 * v:.2f}%",
                va="center",
                fontweight="bold",
                fontsize=10,
            )

    pane(
        0.043,
        0.824,
        "A   Can it predict the body’s movement?",
        "Most likely displacement  ·  256 states × 4 commands",
        ["World + early replay", "Sensory + mixed replay", "Earlier motion model", "World + mixed replay"],
        [real[k]["mode"]["overall"]["mean"] for k in ("world_early", "retina_half", "prior", "world_half")],
        [grey, grey, gold, teal],
    )
    pane(
        0.536,
        0.824,
        "B   Does it imitate the next action?",
        "Top choice  ·  5,747 expert decisions in 61 games",
        ["Corrected belief", "Add senses + record", "Add world context", "Withdraw current read"],
        [motor[k]["mode"]["all"]["mean"] for k in ("belief", "raw", "world", "world_empty")],
        [grey, teal, gold, grey],
    )
    pane(
        0.043,
        0.433,
        "C   Can it use a remembered route?",
        "Arrival with the directly learned whole-store query",
        [
            "Selected · current pose",
            "Selected · query ahead",
            "Ordinary · visible + prior",
            "Ordinary · visible + bank",
        ],
        [remote[k]["reached"]["mean"] for k in ("query_today", "query")]
        + [broad[k]["all"]["success"]["mean"] for k in ("visible_query_empty", "visible_query")],
        [grey, teal, grey, teal],
    )
    pane(
        0.536,
        0.433,
        "D   Does the improvement survive dreaming?",
        "Position matches the recording at step 15  ·  192 starts",
        ["Draw 1 · earlier model", "Draw 1 · mixed world", "Draw 2 · earlier model", "Draw 2 · mixed world"],
        [
            p[t]["pose"]["mean"]
            for p, t in [(after, "historical"), (after, "world"), (second, "historical"), (second, "world")]
        ],
        [gold, teal, gold, teal],
    )
    f.text(
        0.043,
        0.075,
        "Selected routes offered one open and one blocked option. Ordinary starts offered four directions with no terrain filter.",
        color=muted,
        fontsize=10.5,
    )
    f.text(
        0.043,
        0.045,
        "Motion accuracy and arrival do not measure policy return. A valid future can differ from the recorded path.",
        color=muted,
        fontsize=10.5,
    )
    f.savefig(HERE / "readouts.png", dpi=145)
    plt.close(f)


if __name__ == "__main__":
    main()
