"""December's simulator server (20261224_maze_motor/sim.py), but the teacher speaks before the command is given, not while Saccade thinks: what it says can
then take the place of a part of what the motor does. It is sent beside its word on the frame before, which play.py expects.

    sim.py SOCKET SIZE:SEED [SIZE:SEED ...]
"""
import importlib.util, sys
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("december", Path(__file__).resolve().parents[1] / "20261224_maze_motor/sim.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def serve(path, names):
    with Client(path, "AF_UNIX") as line:
        line.send(names)
        mazes, eyes = zip(*S.make(names, path + ".turn"))
        beside, paid, t, before = [S.K.Every(z) for z in mazes], [(0., 0, 0)] * len(mazes), 0, np.zeros((len(mazes), 6, 3), np.uint8)
        line.send([z.colours for z in mazes])
        while True:
            seen, now = [(*z.pose(), *eye.look()) for z, eye in zip(mazes, eyes)], np.full((len(mazes), 6, 3), (6, 0, 0), np.uint8)
            for i, (z, every, (cam, rot, _, _, shown)) in enumerate(zip(mazes, beside, seen)):              # per thing: command (6: no lesson), noticed, in view
                pixels = S.K.fills(shown, z)
                for o, (do, lesson, noticed) in enumerate(every(t, cam, rot.reshape(3, 3), pixels)):
                    now[i, o] = do if lesson else 6, noticed, pixels[o] >= S.K.NOTICE
            line.send([(image, depth.astype(np.float32), cam, rot, z.goal, reward, touched, was, word)
                       for z, (cam, rot, image, depth, _), (reward, _, touched), was, word in zip(mazes, seen, paid, before, now)])
            before, do, t = now, line.recv(), t + 1
            if do is None:
                break
            paid = [z.step(a) for z, a in zip(mazes, do)]


if __name__ == "__main__":
    serve(sys.argv[1], sys.argv[2:])
