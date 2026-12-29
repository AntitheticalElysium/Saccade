"""The teacher's next eight commands, as he plans them at each moment of a recorded walk: from what he has seen by then, for the thing that the motor is asked for.

The recordings can't say them, because the walker wasn't obeying him (his later labels differ from his own continuation in 18% of the cases at the second command, 64% at the eighth: Codex, 20261224_maze_motor_review).
So his plan is rolled forward: his command, the body where that command takes it (LAW), his next command from there, and so on. He sees nothing new on the way. The first is the label that December's motor
learned (20261224_maze_teacher/labels). A plan ends (6: no lesson) where he would touch the thing, since another is asked for then, and where he is lost himself.

    V=~/.cache/sims/memory-maze-venv/bin/python
    $V plans.py law                               # -> OUT/law.npz: how a command moves the body, fitted on 144 recorded walks
    $V plans.py check SIZE MAZES                  # he plays, and is held to his plans: how often does he do, k steps later, what he had planned?
    $V plans.py label PROCESSES [LAST]            # the walks that the training reads, as it reads them (OUT/visits.npz: reading_order.py) -> OUT/plans/NNNN.npy; what is there is kept
"""
import ctypes, gc, os, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261224_maze_teacher"))
RUNS = Path.home() / ".cache/saccade_runs"
OUT, RAW, LABELS = RUNS / "20261229_eight_commands", RUNS / "20261223_maze_judge/raw", RUNS / "20261224_maze_teacher/labels"
STEPS, NONE, TOUCH = 8, 6, 0.8                                           # a thing is touched when the camera is within 0.8 m of its middle (law)


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s], [-s, c]])                                   # rows: ahead, to the left


def law():
    """This step's turn, advance and sideways move, in the axes at its beginning, from this command, the last one, and the last step's motion: a linear law (error 0.006 rad, 0.9 cm, 0.6 cm)."""
    F, Y, near = [], [], []
    for path in sorted(RAW.glob("raw-0000[0-5].npz")):
        z = np.load(path)
        for j in range(24):
            a, cam, rot, wall, touched = z[f"{j}_action"].astype(int), z[f"{j}_cam"][:, :2], z[f"{j}_rot"].reshape(-1, 3, 3), z[f"{j}_wall"] > 0, z[f"{j}_touched"]
            yaw = np.unwrap(np.arctan2(-rot[:, 1, 2], -rot[:, 0, 2]))
            turn, step = np.diff(yaw), np.diff(cam, axis=0)
            for t in range(2, len(a)):
                if not (wall[t] or wall[t - 1]):
                    A = axes(yaw[t])
                    F.append([*np.eye(6)[a[t]], *np.eye(6)[a[t - 1]][1:], turn[t - 1], *(A @ step[t - 1])]), Y.append([turn[t], *(A @ step[t])])
            for t in np.flatnonzero(touched):
                near += [np.linalg.norm(z[f"{j}_objects"][o, :2] - cam[t + 1]) for o in range(len(z[f"{j}_objects"])) if touched[t] >> o & 1]
    F, Y = np.array(F), np.array(Y)
    W = np.linalg.lstsq(F, Y, rcond=None)[0]
    print(f"{len(F)} steps clear of walls; error {(Y - F @ W).std(0).round(4).tolist()} (radians, metres, metres), spread {Y.std(0).round(3).tolist()}; camera to the middle of a thing just touched: {np.percentile(near, [1, 50, 99]).round(2).tolist()} m")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "law.npz", W=W)


def moved(W, command, last, motion):
    f = np.zeros(14)
    f[command] = 1
    if last > 0:
        f[5 + last] = 1
    f[11:] = motion
    return f @ W


def plan(W, player, t, cam, yaw, motion, last, thing, first):
    """player: his (Teacher), having seen all until t. motion, last: the last step's turn and move (in the axes of `yaw`), and its command. first: his command at t. -> [STEPS]."""
    out, xy, n = np.full(STEPS, NONE), cam[:2].astype(float).copy(), player.wall.shape
    if first == NONE:
        return out
    known, command = player.there[player.z.goal] >= 0, first
    for k in range(STEPS):
        out[k] = command
        turn, *step = moved(W, command, last, motion)
        to = xy + step @ axes(yaw)
        x, y = np.clip(player.z.place(to).astype(int), 0, np.array(n)[::-1] - 1)
        if player.wall[y, x] >= 0 and player.open[y, x] < 0:             # a wall he knows: the body stays
            to, step = xy, [0., 0.]
        world, xy, yaw, last = np.array(step) @ axes(yaw), to, yaw + turn, command
        motion = [turn, *(axes(yaw) @ world)]
        if k == STEPS - 1 or known and np.linalg.norm(thing[:2] - xy) < TOUCH:
            break
        player.aim, player.stuck, player.last = None, 0, None
        command = player.act(t, np.r_[xy, cam[2]], np.array([np.cos(yaw), np.sin(yaw)]))
        if player.lost:
            break
    return out


def state(cam, yaw, action, t):
    """The last step's motion in the axes of now, and its command."""
    return ([0., 0., 0.], -1) if t == 0 else ([yaw[t] - yaw[t - 1], *(axes(yaw[t]) @ (cam[t, :2] - cam[t - 1, :2]))], int(action[t - 1]))


def one(a):
    """He plays an official maze for himself -> per step: his plan, whether he knew the thing's place; what he did, and what was asked."""
    import teacher as K
    size, seed, steps = a
    W, z = np.load(OUT / "law.npz")["W"], K.C.Maze(K.Q.MAKE[size], 7_500_000 + seed)
    player, twin, rows, cam, yaw, did = K.Teacher(z, 0., 0), K.Teacher(z, 0., 0), [], [], [], []
    twin.open, twin.wall, twin.searched = player.open, player.wall, player.searched
    for t in range(steps):
        c, mat = z.pose()
        rot, goal = mat.reshape(3, 3), z.goal
        seg = z.cam.render(segmentation=True)[:63, :63]
        on = np.where(seg[..., 1] == K.C.mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)[..., None] == z.geoms
        player.aim = None                                                # (an aim afresh at every step, as for the labels)
        done, own, lesson, knows = player.command(t, c, rot, K.fills(np.where(on.any(-1), on.argmax(-1) + 1, 0), z))
        cam.append(c), yaw.append(np.arctan2(-rot[1, 2], -rot[0, 2]) if not yaw else yaw[-1] + (np.arctan2(-rot[1, 2], -rot[0, 2]) - yaw[-1] + np.pi) % (2 * np.pi) - np.pi)
        twin.there = player.there
        motion, last = state(np.array(cam[-2:]), np.array(yaw[-2:]), did[-1:], len(cam[-2:]) - 1)
        rows.append((*plan(W, twin, t, c, yaw[-1], motion, last, z.d.geom_xpos[z.geoms[goal]], own if lesson else NONE), knows, own if lesson else NONE, goal))
        did.append(done), z.step(done)
    z.env.close()
    return np.array(rows)


def check(size, mazes, steps=1000):
    with Pool(2) as pool:
        games = pool.map(one, [(size, k, steps) for k in range(mazes)])
    for name, want in (("he knows the thing's place", 1), ("he explores", 0)):
        same = [[] for _ in range(STEPS)]
        for g in games:
            for t in range(steps - STEPS):
                if g[t, STEPS] == want:
                    for k in range(STEPS):
                        if g[t, k] < NONE and g[t + k, STEPS + 1] < NONE and (g[t:t + k + 1, STEPS + 2] == g[t, STEPS + 2]).all():
                            same[k].append(g[t, k] == g[t + k, STEPS + 1])
        print(f"{size}x{size}, {name}: k steps later he does what he had planned in {[round(100 * np.mean(s)) for s in same]}% ({len(same[0])} plans; {len(same[-1])} reach the eighth)", flush=True)


def plain():
    """Mazes without their 90 wall pictures (a quarter of a gigabyte each time, three times that while a maze is made): one dot in the place of every one. For labels only: nothing is drawn, and which wall
    gets which picture is drawn as before."""
    import struct, zlib
    from labmaze import assets
    dot, mine = OUT / "dot.png", OUT / f"dot-{os.getpid()}.png"          # a grey picture of 2 x 2 (this Python has no PIL)
    part = lambda name, x: struct.pack(">I", len(x)) + name + x + struct.pack(">I", zlib.crc32(name + x))
    mine.write_bytes(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress((b"\0" + b"\x80" * 6) * 2)) + part(b"IEND", b""))
    os.replace(mine, dot)
    for name in ("wall", "floor"):
        paths = getattr(assets, f"get_{name}_texture_paths")
        setattr(assets, f"get_{name}_texture_paths", lambda style, paths=paths: {k: str(dot) for k in paths(style)})
    sky = assets.get_sky_texture_paths
    assets.get_sky_texture_paths = lambda style: type(sky(style))(*[str(dot)] * 6)


def label(a):
    """The readings of one walk, [(number, goal [T]: what is asked at each frame, the last frame read)]: he sees it once for all of them."""
    import teacher as K
    key, readings = a
    g, j = key.split(":")[1:]
    with np.load(RAW / f"raw-{int(g):05d}.npz") as raw, np.load(LABELS / f"label-20261223_maze_judge-{int(g):05d}.npz") as lab:
        size, seed, cam, rot, pixels, action = (raw[f"{j}_{q}"] for q in ("size", "seed", "cam", "rot", "shown_pixels", "action"))
        teach = np.where(lab[f"{j}_taught"] > 0, lab[f"{j}_teach"], NONE)
    W, z, rot, pixels = np.load(OUT / "law.npz")["W"], K.C.Maze(K.Q.MAKE[int(size)], int(seed)), rot.reshape(-1, 3, 3), pixels.astype(int)
    yaw, things = np.unwrap(np.arctan2(-rot[:, 1, 2], -rot[:, 0, 2])), z.d.geom_xpos[z.geoms].copy()
    player, out = K.Teacher(z, 0., 0), np.full((len(readings), len(action), STEPS), NONE, np.uint8)
    for t in range(min(max(r[2] for r in readings) + 1, len(action))):
        player.notice(t, cam[t], rot[t], pixels[t])
        for p, (_, goal, last) in zip(out, readings):
            if t <= last:
                z.task._current_target_ix = int(goal[t])
                p[t] = plan(W, player, t, cam[t], yaw[t], *state(cam, yaw, action, t), things[goal[t]], int(teach[t, goal[t]]))
    z.env.close()
    for p, (k, *_) in zip(out, readings):
        np.save(OUT / f"plans/{k:04d}.tmp.npy", p)
        os.replace(OUT / f"plans/{k:04d}.tmp.npy", OUT / f"plans/{k:04d}.npy")
    del z, player
    gc.collect(), ctypes.CDLL(None).malloc_trim(0)


def main():
    if sys.argv[1] == "law":
        law()
    elif sys.argv[1] == "check":
        check(int(sys.argv[2]), int(sys.argv[3]))
    else:
        (OUT / "plans").mkdir(parents=True, exist_ok=True)
        v, tic = np.load(OUT / "visits.npz"), time.time()
        todo = {}
        for k, (key, goal, last) in enumerate(zip(v["key"].tolist(), v["goal"], v["last"].tolist())):
            if not (OUT / f"plans/{k:04d}.npy").exists():
                todo.setdefault(key, []).append((k, goal, last))
        todo = list(todo.items())
        with Pool(int(sys.argv[2]), initializer=plain) as pool:
            for n, _ in enumerate(pool.imap_unordered(label, todo[:int(sys.argv[3]) if len(sys.argv) > 3 else None]), 1):
                if n % 50 == 0:
                    print(f"{n} of {len(todo)} walks, {time.time() - tic:.0f} s", flush=True)


if __name__ == "__main__":
    main()
