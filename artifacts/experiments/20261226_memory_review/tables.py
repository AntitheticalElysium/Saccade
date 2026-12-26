"""Build auditable comparisons from completed native and CPU scores. Use no missing intervention as a zero."""

from pathlib import Path
from paired import D, np, json
import io

doc = io.StringIO()


def w(x=""):
    doc.write(x + "\n")


def read(n):
    f = D / (n + ".json")
    return json.loads(f.read_text()) if f.is_file() else None


def c(v, n=3, m=1):
    if v is None:
        return "—"
    z = np.array(v) * m
    return (f"{z[0]:.{n}f} [{z[1]:.{n}f}, {z[2]:.{n}f}]" if z.ndim else f"{z:.{n}f}").replace(
        "-0.000 [0.000, 0.000]", "0.000 [0.000, 0.000]"
    )


def pc(v):
    return c(v, 2, 100)


def table(h, rows):
    w("| " + " | ".join(h) + " |")
    w("|" + "|".join("---" if i == 0 else "---:" for i in range(len(h))) + "|")
    for r in rows:
        assert len(r) == len(h), (r, h)
        w("| " + " | ".join(map(str, r)) + " |")
    w()


def cells():
    w("""# The pilot, measured against the earlier system

These are independent calculations from the saved observations and predictions. Intervals are central 95% resampling intervals over environments, preserving exchange pairs and quartets where relevant. They are conditional on one training per environment, on these data, and on the chosen tape of random looks. Each number is rounded after calculation. A step in these tables is a training update of 1,024 frames unless stated otherwise. Only completed outputs enter the tables.

## The place reader

The earlier agents are AP1.5 for Craftax and the preceding maze world. Matching updates 2,500 and 5,000 means 2.56 and 5.12 million frames respectively. Lower is better. Errors are in the judge's coarse picture units, multiplied by 1,000 for legibility. “With” is the new agent divided by the old. “Off” is the same ratio with both direct spatial reads withheld. “Interaction” divides With by Off. A value below 1 in this last column means that, in relative terms, the comparison favors the new agent more with this route available. The conditional one-step predictions and the part of the stack withheld matter for this interpretation.
""")
    for world, rows in [
        (
            "craftax",
            [
                ("current", "Recent"),
                ("away", "Returned within life"),
                ("away_65", "Same, gap ≥65"),
                ("life", "Earlier life"),
                ("revision", "Changed"),
                ("revision_same", "Changed within life"),
                ("revision_life", "Changed, earlier life"),
                ("revision_minority", "New evidence below 5%"),
                ("unseen", "Unobserved"),
                ("asleep_now", "Sleep onset"),
            ],
        ),
        (
            "maze",
            [
                ("current", "Recent"),
                ("away", "Long return"),
                ("angle", "Other angle"),
                ("all_return", "Both return groups"),
                ("all_return9", "Small"),
                ("all_return15", "Large"),
                ("unseen", "Unobserved"),
            ],
        ),
    ]:
        for k in [1, 2]:
            f = read(f"place_{world}_{k}")
            if not f:
                continue
            w(f"### {world.capitalize()} · {2500 * k:,} updates\n")
            table(
                ["Cell cohort", "Cells", "Old", "New", "With", "Off", "Interaction"],
                [
                    (
                        label,
                        f"{s['cells']:,}",
                        c(s["with_old"], 4, 1e3),
                        c(s["with_new"], 4, 1e3),
                        c(s["ratio"]),
                        c(s["denied"]),
                        c(s["ratio_over_denied"]),
                    )
                    for key, label in rows
                    if (s := f.get(key))
                ],
            )
            w(
                "The pure-noise column isolates the pass starting without current appearance. The separate evaluator still gets actual lighting. “Cost of disabling” divides each agent’s error with retrieval off by its own error with retrieval on, across all noise levels. The floor uses each agent’s actual observation code.\n"
            )
            table(
                [
                    "Cell cohort",
                    "Old cost of disabling",
                    "New cost of disabling",
                    "Pure-noise ratio",
                    "Ratio of floors",
                    "Worlds favoring new",
                ],
                [
                    (
                        label,
                        c(s["gain_old"], 2) + "×",
                        c(s["gain_new"], 2) + "×",
                        c(s["noise"]),
                        c(s["floor"]),
                        str(s["wins"]) + "/" + str(s["worlds"]),
                    )
                    for key, label in rows
                    if (s := f.get(key))
                ],
            )
    w(
        "### First view after death\n\nThese are unchanged places last seen in an earlier life. The illumination split at 0.5 was suggested by checkpoint 2. The first checkpoint is an earlier point on the same training trajectory. Ratios below 1 favor the new system.\n"
    )
    rows = []
    for k in [1, 2]:
        v = read(f"light_{k}")
        if not v:
            continue
        for key, tag in [
            ("respawn any both", "Reset"),
            ("respawn any to_bright", "Reset, bright"),
            ("respawn any to_dark", "Reset, dark"),
            ("after any both", "Later in life"),
        ]:
            s = v["life"][key]
            rows.append([tag, k * 2500, s["cells"], c(s["ratio"]), c(s["denied"]), c(s["noise"]), c(s["floor"])])
    table(["Condition", "Updates", "Cells", "With", "Off", "Pure noise", "Floor"], rows)


def forecasts():
    w("""## The belief and next reward in Craftax

Scores use real observations, commands, health, survival and rewards from the replay, with the predictor queried **before** the outcome. The targets are the next reward bins. Figures here are **thousandths of a nat** per transition. The first two columns are losses. Every change column is positive for a benefit of the new or intact version. “Foreign” replaces Mamba's direct past with a different world's. “Empty” removes it. In the first block of each world there is no such direct historical input for the new reader.

### Original judge, recomputed
""")
    rows = []
    for k in [1, 2]:
        z = read(f"native_{k}")
        if not z:
            continue
        for key, name in [
            ("first64", "First 64"),
            ("late", "Late"),
            ("late_awake", "Late, awake"),
            ("late_asleep", "Late, asleep"),
            ("sleep_once", "First paid waking"),
            ("woken_unpaid", "Later waking"),
        ]:
            s = z["reward"][key]
            rows.append(
                [
                    name,
                    2500 * k,
                    f"{s['n']:,}",
                    c(s["old"][0], 2, 1e3),
                    c(s["new"][0], 2, 1e3),
                    *[c(s[q], 2, 1e3) for q in ("edge", "swap", "erase")],
                ]
            )
    table(
        ["When", "Updates", "Steps", "Old", "New", "Old minus new", "New, foreign cost", "New, empty cost"], rows
    )
    w("""### Same interventions in both agents

The original scorer reads the older agent only with its real past. This extends the same interventions to that checkpoint using the [independent CPU reference](REPLAY.md). “Life” suppresses direct access to earlier lives while preserving the current life. “Additional cost” subtracts the older agent’s cost from the new agent’s, paired by recipient and donor. Late means from observation 1,265. Transitions after deaths carry the actual inserted reset indices.
""")
    rows = []
    for k in [1, 2]:
        z = read(f"paired_{k}")
        if not z or "difference" not in z:
            continue
        for key, scope in [("late", "Late"), ("late_awake", "Late, awake"), ("late_asleep", "Late, asleep")]:
            for arm, extra, lab in [
                ("other", "extra_swap", "Foreign"),
                ("empty", "extra_erase", "Empty"),
                ("life", "extra_life", "Life"),
            ]:
                v = [z[n]["reward"][key][term] for n, term in (("old", arm), ("new", arm), ("difference", extra))]
                rows.append([f"{scope} · {lab}", k * 2500, *[c(a, 2, 1e3) for a in v]])
    table(["When and how", "Updates", "Old cost", "New cost", "Additional cost"], rows)
    w(
        "Mean deviation of CPU from native on the same late subset, in the same units. For denials the discrepancy is between intervention effects. The correlation is for the unedited reward log probabilities on the whole panel.\n"
    )
    rows = []
    for k in [1, 2]:
        z = read(f"paired_{k}")
        if not z:
            continue
        for who in ("old", "new"):
            if who not in z or "control_own" not in z[who]:
                continue
            r = z[who]
            rows.append(
                [
                    who,
                    2500 * k,
                    *[c(r.get("control_" + s, {}).get("late"), 3, 1e3) for s in ("own", "other", "none")],
                    c(r["control_own"]["corr"], 6),
                ]
            )
    table(["Agent", "Updates", "Own", "Foreign", "Empty", "Correlation"], rows)
    h = read("contact_effect")
    if h:
        w(
            "### Is there evidence about a particular mechanic?\n\nStill in thousandths of a nat. Both histories are borrowed. Each recipient gets one donor matching the named law and another with a different value. Each donor serves in both conditions. Positive means the donor with the right law helped more. Event-specific splits are exploratory and must be read alongside all steps. Attacks were inferred independently from the recorded creature and cooldown transitions. See [protocol](HARM.md).\n"
        )
        rows = []
        for k in [1, 2]:
            z = read(f"paired_{k}")
            if not z or f"new{k}" not in h:
                continue
            for law, label, key in [
                ("recover_period", "Recovery period, all late", "late"),
                ("recover_period", "Recovery period, regained health", "late_recovery"),
                ("zombie_damage", "Zombie damage, all late", "late"),
                ("hits", "Zombie damage, awake attack", "late_attack"),
                ("hits", "Zombie damage, other injury", "late_minus"),
                ("hits", "Zombie damage, cleaner hits", "late_clean"),
            ]:
                v = [(z[who][law] if law != "hits" else h[f"{who}{k}"])[key] for who in ("old", "new")]
                rows.append([label, 2500 * k, v[0]["n"], v[0]["groups"], *[c(q["delta"], 2, 1e3) for q in v]])
        table(["Law and cohort", "Updates", "Steps", "Quartets", "Old benefit", "New benefit"], rows)


def actions():
    w("""## Does the motor use what it asks for?

Each score is the percentage of commands matching a scripted or trained teacher from a recorded state. Changes are percentage points. Positive means the original motor did better. Interventions alter the motor's direct memory only. The full belief and world remain. The history comparison can measure a requirement of the teacher, which is distinct from needing that history to earn reward. The first eight decisions of each window are excluded.
""")
    for world in ("craftax", "maze"):
        for k in [1, 2]:
            z = read(f"motor_{world}_{k}")
            if not z:
                continue
            w(f"### {world.capitalize()} · {2500 * k:,} updates\n")
            if world == "craftax":
                names = [
                    ("labels", tag, shown)
                    for tag, shown in [
                        ("awake", "All awake"),
                        ("old awake", "History-sensitive"),
                        ("recent awake", "Others"),
                        ("old change", "Change command"),
                        ("old turn", "Change direction"),
                        ("old do", "Interact"),
                        ("old build", "Build"),
                    ]
                ]
            else:
                names = [
                    ("registered", "old", "Original exam"),
                    ("corrected", "old", "Corrected exam"),
                    ("corrected", "all", "All valid"),
                ]
                names += [
                    ("corrected", tag, shown)
                    for tag, shown in [
                        ("old known", "Known, sensitive"),
                        ("old search", "Search, sensitive"),
                        ("only item", "Target alone"),
                        ("only layout", "Layout alone"),
                        ("both", "Both"),
                        ("hidden65", "Hidden ≥65"),
                        ("old unpaid", "Same, no payment"),
                        ("old paid", "Same, earlier payment"),
                        ("shown", "Shown"),
                        ("just_switched", "New instruction"),
                    ]
                ]
            v = []
            for which, key, title in names:
                q = z[which].get(key)
                if not q:
                    continue
                v.append(
                    [
                        title,
                        f"{q['n']:,}",
                        pc(q["own"]["acc"][0]),
                        *[
                            pc(q[n]["drop"]) if n in q else "—"
                            for n in ("another world's", "none", "last 64 steps", "handed over")
                        ],
                    ]
                )
            table(
                [
                    "Cohort",
                    "Decisions",
                    "Intact %",
                    "Foreign cost",
                    "Empty cost",
                    "64 only cost",
                    "Target filter cost",
                ],
                v,
            )
            if world == "maze":
                x = z["correction"]
                w(
                    f"The earlier and corrected teachers disagree on {x['old_labels_disagree']:,} jointly valid decisions. The two definitions of history sensitivity admit {x['legacy']:,} and {x['revised']:,}, with {x['overlap']:,} in common. See [teacher check](MAZE.md).\n"
                )
    w("""### Controlled hidden goals

Same evidence up to the choice, two different instructions for previously noticed objects absent at pixel level for at least 65 steps, two incompatible teacher commands. “Both” requires getting both commands right on the same history. “Assignment” compares the mean of the two correct-label accuracies to the mean after interchanging their labels. It is zero for an agent that gives the same answer to both instructions. The paired unit is a maze.

The instantaneous switch uses 12 enriched mazes. The sustained assignments are a subset for which both instructions can be held legally and still result in the very same recorded rewards up to that decision. The historical motor is a positive control on that test. These results come from CPU replays. See [current cue](CUE_TEST.md), [sustained cue](CONSISTENT.md), and [historical comparison](OLDER_MOTOR.md).
""")
    rows = []
    for k in (1, 2):
        r = read(f"cue_{k}")
        if r:
            s = r["choices"]["strict"]
            rows.append(["One decision", 2500 * k, 905, pc(s["change"]), pc(s["both"]), pc(s["net_gain"])])
        r = read(f"coherent_{k}")
        if r:
            s = r["sustained"]["strict"]
            rows.append(["Sustained", 2500 * k, s["n"], pc(s["change"]), pc(s["both"]), pc(s["net"])])
    r = read("historical_motor")
    if r:
        s = r["all"]["old"]
        rows.append(
            ["Historical, sustained", "3,000 motor", r["all"]["n"], pc(s["switched"]), pc(s["both"]), pc(s["net"])]
        )
    table(["Test", "Updates", "Pairs", "Switched %", "Both %", "Assignment benefit"], rows)


def sharing():
    w("""## Do the losses interfere?

Each entry is the estimated fraction of a receiving module's own progress undone by another module's gradients on the common projections, in percent. Negative estimates favor the recipient. These are products across different microbatches, with an adaptive scale. The interval resamples blocks of approximately 200 updates. Where estimates of self-progress can cross zero the ratio is unstable. Intervals in this table use only positive denominator draws and report the share omitted. The direct pilot scorer uses all draws.
""")
    rows = []
    for env in ("craftax", "maze"):
        z = read(f"learning_{env}")
        if z is None or z["limit"] != 5000:
            continue
        for who in ("world", "belief", "motor"):
            r = z["proxy"]["all"]["all"][who]
            rows.append(
                [
                    env + " · " + who,
                    *[c(r.get(by), 2) if by != who else "—" for by in ("world", "belief", "motor")],
                    c(100 * r["negative_share_draws"], 2),
                ]
            )
    table(["Recipient", "By world", "By belief", "By motor", "Draws excluded %"], rows)
    w(
        "Product magnitudes can differ substantially. A negative diagonal on an individual field is possible because this is a cross-microbatch estimate. This diagnostic is distinct from a run with private projections. See [the research note](RESEARCH.md#7-additional-checks-on-the-interpretation)."
    )


if __name__ == "__main__":
    cells()
    forecasts()
    actions()
    sharing()
    (D / "COMPARISON.md").write_text(doc.getvalue())
