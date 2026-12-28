"""Does the instruction alone decide which reward Mamba foresees? Codex's test (../20261227_localization_review/paired_goals.py), as it is, put to AP1.6, its files kept here. At 1,019 first touches of the recorded
walks, the thing asked for since the last reward is replaced by another that the player hadn't touched: the same walk, the same looks, two instructions. Right: a reward foreseen (over a half) under the one, and
not under the other.

    G="bash ../20261226_query_speed/run.sh gpu maze ../20261227_ap16_mazes/paired.py"
    $G 10          # the tenth checkpoint -> run/probes_ap1610/, paired_goals.json, and the same pairs as December's agent foresaw them at its first and last checkpoints (97.3% [96.1, 98.3] at the last)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261227_localization_review"))
import paired_goals as G

G.H, G.ROOT = HERE, HERE / "run"                                         # (its packages are found beside this folder, as beside its own)
G.judge("ap16", int(sys.argv[1]))
G.report([f"ap16{int(sys.argv[1])}"])
