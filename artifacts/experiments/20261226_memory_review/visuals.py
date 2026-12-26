"""Plot paired diagnostics directly from completed score files."""

from pathlib import Path
import os, json
import numpy as np

D = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(D / "run" / "mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

for p in Path("/usr/share/fonts/Fira_Sans").glob("*.ttf"):
    fm.fontManager.addfont(str(p))
plt.rcParams.update(
    {
        "font.family": "Fira Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
NAVY = "#152940"
DIM = "#526478"
GREEN = "#00675E"
RED = "#A73E2A"
SOFT = "#F2F6F8"
LINE = "#D9E1E9"
EARLY = "#8F6324"
BLUE = "#155C96"


def load(key):
    return json.loads((D / (key + ".json")).read_text())


def fighead(kicker, headline, detail, h=7.9):
    fig = plt.figure(figsize=(12.5, h), facecolor="white")

    def t(x, y, body, size=12, color=NAVY, heavy=False, right=False):
        return fig.text(
            x,
            y,
            body,
            ha="right" if right else "left",
            va="center",
            color=color,
            fontsize=size,
            weight="semibold" if heavy else "normal",
        )

    t(0.05, 0.945, kicker, 11, GREEN, True)
    t(0.05, 0.87, headline, 23, NAVY, True)
    t(0.05, 0.803, detail, 12.5, DIM)
    return fig, t


def save(f, name):
    f.savefig(D / (name + ".png"), dpi=152, facecolor="white")
    f.savefig(D / "run" / (name + "_check.png"), dpi=83, facecolor="white")
    plt.close(f)


def visual():
    keys = [k for k in [1, 2] if (D / f"light_{k}.json").is_file()]

    def collect(k):
        v = load(f"place_craftax_{k}")
        q = load(f"light_{k}")["life"]
        return [
            v["revision_same"],
            v["away"],
            v["life"],
            q["respawn any to_bright"],
            q["respawn any to_dark"],
            q["after any both"],
        ]

    labels = [
        "Revised within a life",
        "Unchanged within a life",
        "Unchanged across lives",
        "Reset in bright light",
        "Reset in dim light",
        "After the reset frame",
    ]
    data = [collect(k) for k in keys]
    fig, t = fighead(
        "SACCADE     /     CRAFTAX                                     PLACE MEMORY",
        "The first view after a death changes the comparison",
        "Change in coarse picture error versus AP1.5 at the same training age. Lower is better.",
    )
    lo, hi = 0.366, 0.864
    floor, top = 0.175, 0.702
    n = len(labels)
    pos = lambda a: top - (top - floor) * (a + 0.5) / n
    r = fig.add_axes([lo, floor, hi - lo, top - floor])
    r.set_facecolor("none")
    limits = np.array([q["ratio"] for x in data for q in x])
    minx = min(-70, np.floor((limits.min() - 1) * 10) * 10 - 5)
    maxx = max(80, np.ceil((limits.max() - 1) * 10) * 10 + 5)
    r.set_xlim(minx, maxx)
    r.set_ylim(-0.5, n - 0.5)
    r.invert_yaxis()
    r.set_yticks([])
    ticks = np.arange(np.ceil(minx / 25) * 25, maxx + 1, 25, dtype="int")
    r.set_xticks(ticks, [(str(x) + "%").replace("-", "−") for x in ticks], fontsize=10, color=DIM)
    for v in ticks:
        r.axvline(v, c=LINE if v else DIM, lw=0.8 if v else 1.2, zorder=1)
    for j, name in enumerate(labels):
        if j >= 3:
            fig.add_artist(
                Rectangle((0.041, pos(j + 0.5)), 0.92, (top - floor) / n, ec="none", fc=SOFT, zorder=-2)
            )
        t(0.053 if j < 3 else 0.071, pos(j), name, 12.6, NAVY, j < 3)
        t(0.338, pos(j), f"{data[-1][j]['cells']:,}", 11, DIM, False, True)
        for l, k in enumerate(keys):
            a, b, c = 100 * (np.array(data[l][j]["ratio"]) - 1.0)
            clr = EARLY if k == 1 else GREEN
            y = j + (0.14 if k == 2 else -0.14) if len(keys) > 1 else j
            r.plot([b, c], [y, y], lw=1.6, c=clr, solid_capstyle="round")
            r.plot([a], [y], "o", mec=clr, mew=1.6, ms=6, mfc=clr if k == 2 else "white", zorder=4)
            if k == 2:
                t(
                    0.938,
                    pos(j),
                    f"{a:+.1f}%".replace("-", "−"),
                    12.5,
                    GREEN if c < 0 else RED if b > 0 else NAVY,
                    True,
                    True,
                )
    for x, txt, right in [(0.053, "Cohort", False), (0.338, "Cells", True), (0.938, "5,000", True)]:
        t(x, 0.742, txt, 11, DIM, True, right)
    for x, k in [(0.407, 1), (0.638, 2)]:
        clr = EARLY if k == 1 else GREEN
        fig.add_artist(
            Line2D(
                [x],
                [0.742],
                transform=fig.transFigure,
                linestyle="None",
                marker="o",
                mec=clr,
                mfc="white" if k == 1 else clr,
                ms=6,
                mew=1.6,
            )
        )
        t(x + 0.015, 0.742, f"{2500 * k:,} updates", 11, clr, True)
    t(
        0.051,
        0.090,
        "The shaded rows split the cross-life total. Bright and dim use an exploratory threshold of 0.5 on current light.",
        10.4,
        DIM,
    )
    t(
        0.051,
        0.052,
        "Lines show paired 95% intervals across worlds. Each design was trained once. Real history and measured poses are supplied.",
        10.4,
        DIM,
    )
    save(fig, "craftax")


def actions():
    z = load("historical_motor")["all"]
    n = z["n"]
    fig, t = fighead(
        "SACCADE     /     MEMORY MAZE                          GOAL SWITCH",
        "Same walk, two hidden targets",
        "At each decision the teacher picks a different command for each goal. Both goal histories are valid.",
        6.55,
    )
    tt = [("Old motor", "old", NAVY), ("Pilot at 2,500", "joint1", EARLY), ("Pilot at 5,000", "joint2", GREEN)]
    charts = [("switched", "Changed command"), ("both", "Both commands correct")]
    for k, (f, head) in enumerate(charts):
        x = 0.245 + 0.365 * k
        t(x, 0.693, head, 14, NAVY, True)
        ax = fig.add_axes([x, 0.293, 0.305, 0.34])
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.54, 2.54)
        ax.invert_yaxis()
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=10, color=DIM)
        for v in (0, 25, 50, 75, 100):
            ax.axvline(v, c=LINE, lw=0.8, zorder=0)
        for j, (name, key, clr) in enumerate(tt):
            a, b, c = np.array(z[key][f]) * 100
            ax.barh(j, a, height=0.36, color=clr, zorder=2)
            ax.plot([b, c], [j, j], color="#7698AA", lw=1.9, zorder=3, solid_capstyle="round")
            ax.plot(a, j, "o", ms=6, color=clr, mec="white", zorder=4)
            ax.text(104, j, f"{a:.1f}%", color=clr, fontsize=12.4, fontweight="semibold", va="center")
            if not k:
                t(0.05, 0.633 - 0.34 * (j + 0.54) / 3.08, name, 13.2, clr, True)
    t(
        0.05,
        0.198,
        f"{n:,} paired decisions in {z['mazes']} large mazes. Both targets were seen earlier and invisible for at least 65 steps.",
        10.7,
        NAVY,
        True,
    )
    t(
        0.05,
        0.140,
        "The old motor had a mature world, a pictured goal, and experience of its own play. The pilot learns from recorded walks.",
        10.55,
        DIM,
    )
    t(
        0.05,
        0.094,
        "The replays match actions, prior rewards, observations and sampled patches. Lines show 95% intervals by maze.",
        10.55,
        DIM,
    )
    t(
        0.05,
        0.050,
        "This tests a decision under two instructions. It does not measure reward from autonomous play.",
        10.55,
        DIM,
    )
    save(fig, "goals")


if __name__ == "__main__":
    if (D / "light_2.json").is_file():
        visual()
    if (D / "historical_motor.json").is_file() and "joint2" in load("historical_motor")["all"]:
        actions()


def memory():
    x = load("paid_effect")
    f, t = fighead(
        "SACCADE     /     CRAFTAX                                SINGLE-EVENT TEST",
        "Which +1 changed the next prediction?",
        "I tested what Mamba predicted on later wakings after hiding one earlier record from its direct memory.",
        7.7,
    )
    a = f.add_axes([0.38, 0.20, 0.421, 0.478])
    a.set_facecolor("none")
    tags = [
        ("earlier", "Other +1, earlier"),
        ("event", "First rewarded waking"),
        ("later", "Other +1, later"),
        ("sleep_exchange", "Move both within sleep"),
        ("day_exchange", "Move both to an awake moment"),
    ]
    y = np.array([0, 1, 2, 3.5, 4.5])
    at = lambda q: 0.20 + 0.478 * (1 - (q + 0.5) / 5.5)
    a.set_ylim(5, -0.5)
    a.set_xlim(0.82, 1.93)
    a.set_yticks([])
    ticks = [1, 1.25, 1.50, 1.75]
    a.set_xticks(ticks, [str(x) + "×" for x in ticks], color=DIM)
    for q in ticks:
        a.axvline(q, color=LINE if q > 1 else DIM, lw=0.9, zorder=0)
    f.add_artist(Rectangle((0.04, at(5)), 0.914, at(3) - at(5), fc=SOFT, ec="none", zorder=-1))
    t(0.054, 0.735, "Record withheld", 11, DIM, True)
    t(0.382, 0.735, "Odds of another payout, relative to intact memory", 11, DIM, True)
    t(0.922, 0.735, "Pilot", 11, DIM, True, True)
    for n, (key, name) in enumerate(tags):
        t(0.054, at(y[n]), name, 12, NAVY, key == "event")
        if n < 3:
            t(
                0.054,
                at(y[n] + 0.245),
                f"{100 * x['new']['repeat']['weight_' + key][0]:.1f}% of head 1 attention",
                9,
                DIM,
            )
        for who, clr, dy in [("new", GREEN, 0.105), ("old", EARLY, -0.105)]:
            if who not in x or (n > 2 and who == "old"):
                continue
            effect, lo, hi = np.exp(x[who]["repeat"]["log_odds_" + key])
            row = y[n] + (dy if n < 3 else 0.0)
            a.plot([lo, hi], [row, row], lw=1.8, color=clr)
            a.plot(effect, row, "o", ms=6.5, mfc=clr if who == "new" else "white", mew=1.55, mec=clr, zorder=4)
            if who == "new":
                t(0.92, at(y[n]), f"{effect:.2f}×", 12.5, clr if effect > 1.15 else NAVY, True, True)
    t(0.054, at(2.84), "Move the reward and its prediction error", 10.4, DIM, True)
    for x0, clr, name in [(0.054, EARLY, "AP1.5"), (0.217, GREEN, "Pilot")]:
        if name == "AP1.5" and "old" not in x:
            continue
        f.add_artist(
            Line2D(
                [x0],
                [0.115],
                transform=f.transFigure,
                linestyle="None",
                marker="o",
                mec=clr,
                mfc="white" if clr == EARLY else clr,
                ms=6,
                mew=1.6,
            )
        )
        t(x0 + 0.015, 0.115, name, 10.8, clr, True)
    t(0.375, 0.115, "1,042 repeat wakings across 142 worlds. Lines show paired 95% intervals.", 10.3, DIM)
    t(
        0.049,
        0.061,
        "Odds compare an extra +1 to the actual reward bin. Values above 1 mean the edit made another payout seem more likely.",
        10.4,
        DIM,
    )
    save(f, "event")


if __name__ == "__main__" and (D / "paid_effect.json").exists():
    memory()
