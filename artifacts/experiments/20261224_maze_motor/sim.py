"""Some mazes, one step at a time, for play.py (the simulator has its own Python). Beside each, the teacher says what it would do for every thing in it.

    sim.py SOCKET SIZE:SEED [SIZE:SEED ...]
    sim.py check SIZE:SEED [SIZE:SEED ...]         # Eye's pictures against those of collect.Maze.look, bit for bit
"""
import ctypes, fcntl, gc, mmap, os, sys
from multiprocessing.connection import Client
from pathlib import Path

import mujoco
import numpy as np
from OpenGL import GL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "20261224_maze_teacher"))
import teacher as K

C, GEOM = K.C, int(mujoco.mjtObj.mjOBJ_GEOM)


class Eye:
    """collect.Maze.look with the scene laid out once a step, not three times, and drawn twice, not three times: colour and depth come from one drawing."""

    def __init__(self, z):
        self.z, m = z, z.inner.physics.model
        self.near, self.far, self.at = m.vis.map.znear * m.stat.extent, m.vis.map.zfar * m.stat.extent, [0] * len(z.geoms)
        self.rgb, self.ids, self.depth = np.empty((64, 64, 3), np.uint8), np.empty((64, 64, 3), np.uint8), np.empty((64, 64), np.float32)
        z.look()                                                         # the renderer holds the walls' pictures by now, 90 of them, of which a maze shows
        t, page, m = z.m.tex_data, mmap.PAGESIZE, z.m                    # a few. The simulator's copy (266 MB) and the renderer's of the others (400 MB) are given back
        first, last = -(-t.ctypes.data // page) * page, (t.ctypes.data + t.nbytes) // page * page
        assert ctypes.CDLL(None, use_errno=True).madvise(ctypes.c_void_p(first), ctypes.c_size_t(last - first), 4) == 0        # MADV_DONTNEED
        shown = set(m.mat_texid[np.unique(m.geom_matid[m.geom_matid >= 0])].ravel().tolist()) | {i for i in range(m.ntex) if m.tex_type[i] == mujoco.mjtTexture.mjTEXTURE_SKYBOX}
        with z.inner.physics.contexts.gl.make_current() as ctx:
            ctx.call(lambda: [GL.glDeleteTextures([int(z.inner.physics.contexts.mujoco.ptr.texture[i])]) for i in range(m.ntex) if i not in shown])

    def draw(self):
        cam, context = self.z.cam, self.z.inner.physics.contexts.mujoco.ptr
        scene = cam.scene
        mujoco.mjr_render(cam._rect, scene.ptr, context)
        mujoco.mjr_readPixels(self.rgb, self.depth, cam._rect, context)
        with scene.override_flags({mujoco.mjtRndFlag.mjRND_SEGMENT: True, mujoco.mjtRndFlag.mjRND_IDCOLOR: True}):
            mujoco.mjr_render(cam._rect, scene.ptr, context)
        mujoco.mjr_readPixels(self.ids, None, cam._rect, context)

    def look(self):
        gl = self.z.inner.physics.contexts.gl
        self.z.cam.update()
        with gl.make_current() as ctx:
            ctx.call(self.draw)
        scene, ids, shown = self.z.cam.scene.ptr, self.ids.astype(np.uint32) @ np.array([1, 1 << 8, 1 << 16], np.uint32), np.zeros((64, 64), np.uint8)
        for i, thing in enumerate(self.z.geoms):                         # where each thing is in the scene's list: where it was, usually
            here = lambda j: 0 <= j < scene.ngeom and scene.geoms[j].objtype == GEOM and scene.geoms[j].objid == thing
            if not here(self.at[i]):
                self.at[i] = next(filter(here, range(scene.ngeom)), -1)
            if self.at[i] >= 0:
                shown[ids == scene.geoms[self.at[i]].segid + 1] = i + 1
        depth = self.near / (1 - self.depth * (1 - self.near / self.far))
        rgb, depth, shown = (gl.to_pixels(x)[:63, :63] for x in (self.rgb, depth, shown))
        return np.dstack([rgb, C.depth_code(depth)]), np.minimum(depth[np.ix_(C.CELL, C.CELL)], C.DEPTH[1]), shown.copy()


def make(names, turn=None):
    """One maze after the other, and one process at a time (turn: the file they queue for): a maze takes three times its memory while it is made."""
    for size, seed in (a.split(":") for a in names):
        with open(turn or os.devnull, "w") as queue:
            if turn:
                fcntl.flock(queue, fcntl.LOCK_EX)
            z = C.Maze(K.Q.MAKE[int(size)], int(seed))
            eye = Eye(z)
            gc.collect(), ctypes.CDLL(None).malloc_trim(0)
        yield z, eye


def check(names, steps=300):
    """Against a second maze of the same seed which nobody has touched, given the same commands."""
    for name, (z, eye) in zip(names, make(names)):
        size, seed = name.split(":")
        whole, rng, seen = C.Maze(K.Q.MAKE[int(size)], int(seed)), np.random.default_rng(0), 0
        for t in range(steps):
            ours, theirs = eye.look(), whole.look()
            assert np.array_equal(z.pose()[0], whole.pose()[0]) and all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(ours, theirs)), (name, t)
            seen += ours[2].any()
            a = int(rng.choice([1, 1, 1, 2, 3, 4, 5]))
            assert z.step(a) == whole.step(a)
        print(f"{name}: {steps} pictures, depths and things the same, bit for bit; something in view in {seen}")


def serve(path, names):
    with Client(path, "AF_UNIX") as line:
        line.send(names)                                                 # who is calling
        mazes, eyes = zip(*make(names, path + ".turn"))
        beside, paid, t, advice = [K.Every(z) for z in mazes], [(0., 0, 0)] * len(mazes), 0, np.zeros((len(mazes), 6, 3), np.uint8)
        line.send([z.colours for z in mazes])
        while True:
            seen = [(*z.pose(), *eye.look()) for z, eye in zip(mazes, eyes)]
            line.send([(image, depth.astype(np.float32), cam, rot, z.goal, reward, touched, said)
                       for z, (cam, rot, image, depth, shown), (reward, wall, touched), said in zip(mazes, seen, paid, advice)])
            advice = np.full((len(mazes), 6, 3), (6, 0, 0), np.uint8)    # the teacher speaks while Saccade thinks, and is heard with the next frame.
            for i, (z, every, (cam, rot, _, _, shown)) in enumerate(zip(mazes, beside, seen)):              # Up to six things: command (6: no lesson), noticed, in view
                pixels = K.fills(shown, z)
                for o, (do, lesson, noticed) in enumerate(every(t, cam, rot.reshape(3, 3), pixels)):
                    advice[i, o] = do if lesson else 6, noticed, pixels[o] >= K.NOTICE
            do, t = line.recv(), t + 1
            if do is None:
                break
            paid = [z.step(a) for z, a in zip(mazes, do)]


if __name__ == "__main__":
    check(sys.argv[2:]) if sys.argv[1] == "check" else serve(sys.argv[1], sys.argv[2:])
