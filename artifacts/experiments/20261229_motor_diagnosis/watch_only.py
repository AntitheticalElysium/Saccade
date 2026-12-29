"""December's motor trained once more, everything the same but one thing: its own games, corrected by the teacher, never join its lessons. Those streams go on reading recorded walks.
It still plays the same practice mazes at the same moments, so that the two can be compared all along; those games are read and thrown away.

    ./watch.sh [--updates N]            # -> OUT/watch_only/ckpt.pt, log.jsonl
"""
import shutil, sys
from pathlib import Path

import train as T                                                        # December's own, commit e85fcfc5 (watch.sh), as motor.py

plain = T.Player


class Player(plain):
    def ask(self, checkpoint, mazes, steps, seed, folder):
        self.folder, done = Path(folder), int(Path(folder).name) * 100
        if done % 500 == 0:                                              # a copy on the way, to see how the skills grow
            shutil.copy(checkpoint, Path(checkpoint).with_name(f"ckpt-{done}.pt"))
        super().ask(checkpoint, mazes, steps, seed, folder)

    def answer(self):
        out = super().answer()
        shutil.rmtree(self.folder)                                       # (200 MB a round)
        return out


T.Player, T.L.kept = Player, lambda path: []                             # the one change
T.HERE = Path(T.L.__file__).resolve().parent                             # where motor.yaml is

if __name__ == "__main__":
    sys.argv[1:1] = ["watch_only", "0", "--out", str(Path.home() / ".cache/saccade_runs/20261229_motor_diagnosis")]
    T.main()
