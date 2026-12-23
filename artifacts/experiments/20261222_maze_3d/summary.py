"""A checkpoint's readings on one page (pilot.sh).      python summary.py FOLDER"""
import json, sys
from pathlib import Path

R = Path(sys.argv[1])
load = lambda n: json.loads((R / n).read_text()) if (R / n).exists() else None
pct = lambda r, e: f"{100 * r['all'][0] / e:+.1f}% [{100 * r['all'][1] / e:+.1f}, {100 * r['all'][2] / e:+.1f}]"
d, t, eye = load("judge_dev.json"), load("judge_turns.json"), load("eye.json")
if d:
    m = d["recall"]
    print(f"MEMORY of places unseen for 65 steps or more: {m['verdict'].upper()}   (drawn from pure noise: {d['recall_drawn']['verdict']})")
    for k in ("long returns", "long returns, seen from a similar direction", "long returns, from other directions only", "long returns, objects"):
        e = m[k]["error with its own"]
        print(f"  {k:46s} saves " + ", ".join(f"{pct(m[k][f'saved against {a}'], e)} against {a}" for a in ("none", "average contents", "another maze's contents")))
    print(f"  from other directions: {m['from other directions']}")
if t:
    m = t["recall"]
    e = m["after a whole turn"]["error with its own"]
    print(f"AFTER A WHOLE TURN: {m['verdict'].upper()}   saves {pct(m['after a whole turn']['saved against none'], e)} against none ({m['after a whole turn']['cells']} cells)")
if d:
    v, w, c = d["move"], d["draw"], d["count"]
    b = v["beyond what blindness gives"]["all"]
    print(f"WALLS: {'known' if v['knows walls'] else 'NOT known'}   holds back {100 * v['held back at a wall beyond the open, of the motion']['all'][0]:.0f}% of the motion at a wall (truly {100 * v['truly']:.0f}%, blind {100 * v['without seeing']:.0f}%); beyond blindness {100 * b[0]:+.1f} [{100 * b[1]:+.1f}, {100 * b[2]:+.1f}]")
    print(f"COMMANDS: motion {'follows' if v['follows commands'] else 'DOES NOT follow'} ({v['commands whose own motion is nearest, %']:.0f}% nearest), pictures {'follow' if w['pictures follow commands'] else 'DO NOT follow'} ({w['commands whose own picture is nearest, %']:.0f}%)")
    print(f"INSTRUCTION: {'followed' if c['follows the prompt'] else 'NOT followed'}   P(reward) {c['P(reward), the prompted object touched']:.3f} for the object asked for, {c['P(reward), another touched']:.3f} for another; it {'MOVES' if v['the prompt moves the body'] else 'does not move'} the body")
    for k, q in d["parts"].items():
        print(f"PARTS, {k}: " + ", ".join(f"{name.split(',')[0]} saves {x[0]:+.1f}% [{x[1]:+.1f}, {x[2]:+.1f}]" for name, x in q.items()))
    print("DISTANCE read from a token: " + ", ".join(f"{k}: median error {q['median error, %']:.0f}%, within 15% in {q['within 15%, % of cells']:.0f}% of cells" for k, q in d["distance"].items()))
if eye:
    print(f"EYE: do looks differ? Agreement between noises {eye['visual: agreement between noises']:.2f} (AP1.5 at the same point 0.85, untrained 0.14); the preferred look, scored again {eye['visual: the preferred look, scored again (nats per value)'][0]:+.5f} (0.0554; 0); before a reward {eye['outcome: the best look against the average, before a reward (nats)'][0]:+.3f} (0.317; 0.031)")
u = R / "in_use.txt"
if u.exists():
    print("IN USE: each part removed or falsified, the trainer's own losses")
    print("".join("  " + l + "\n" for l in u.read_text().splitlines() if "g1" in l), end="")
o = R / "objects.txt"
if o.exists():
    print("HIDDEN OBJECTS, from the stored codes alone:")
    print("".join("  " + l + "\n" for l in o.read_text().splitlines() if "seed" in l), end="")
