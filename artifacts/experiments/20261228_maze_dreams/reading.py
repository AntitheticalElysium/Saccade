"""What AP1.6's dreams are worth, on the 96 held-out mazes, against what really followed (PLAN.md). Nothing is trained.

    G="bash ../20261226_query_speed/run.sh gpu maze ../20261228_maze_dreams/reading.py"
    $G practice CHECKPOINT OUT.npz [MAZES]     # 32 steps from every 64th moment of every maze: what AL1 would practise in
    $G published CHECKPOINT OUT.npz [MAZES]    # 500 steps watched, the next 500 imagined, in the 48 small mazes (the test of arXiv 2611.25610)
    $G short CHECKPOINT OUT.npz [MAZES]        # its shorter version: 256 and 64
    $G sources CHECKPOINT OUT.npz [MAZES]      # what breaks a long dream: each of its sources left as life left it, one at a time, and all but one
    $G evidence|practice_evidence CHECKPOINT OUT.npz [MAZES]     # the published test and practice again, when what is dreamt isn't filed, or is filed in doubt
    .venv/bin/python reading.py table OUT.npz
    .venv/bin/python reading.py film OUT.npz OUT.mp4     # what was really there, and its dreams, side by side
"""
import subprocess, sys, time
from pathlib import Path

import numpy as np

RAW, SQUARE = Path.home() / ".cache/saccade_runs/20261223_maze_judge/raw", 2.                    # (a square of the map is 2 m wide)
JUMP = "in one jump, told the place"
FILM = 6                                                                 # mazes whose dreams are kept as pictures

# What a dream is told of its true way, beside the commands: nothing; its heading at every step (as the published models are); or its whole place, so that the pictures are judged alone.
HEADING, PLACE = (lambda rec, t: dict(turn=rec.motion(t)[:, 2])), (lambda rec, t: dict(camera=(*rec.camera(t), rec.motion(t))))
ALONE, SOURCES = (lambda rec, t: {}), ("memory", "window", "record", "belief")
FILES_NOTHING, FILES_IN_DOUBT, DOUBTED = "files nothing", "files in doubt", ("doubted",)
# name: what it is told, whether it remembers another maze, and which of its sources stay as life left them (dream.SOURCES); or DOUBTED: all that it dreams is filed, for what it is
KINDS = {"by itself": (ALONE, False, ()), "told its heading": (HEADING, False, ()), "told its place": (PLACE, False, ()), "told its place, another maze's memory": (PLACE, True, ()),
         **{f"told its place, only its {x} dreamt": (PLACE, False, tuple(y for y in SOURCES if y != x)) for x in SOURCES}, **{f"told its place, all dreamt but its {x}": (PLACE, False, (x,)) for x in SOURCES},
         "by itself, resting on what it lived": (ALONE, False, SOURCES), "told its heading, resting on what it lived": (HEADING, False, SOURCES),
         **{f"{name}, {how}": (told, False, what) for how, what in ((FILES_NOTHING, ("memory",)), (FILES_IN_DOUBT, DOUBTED)) for name, told in (("by itself", ALONE), ("told its heading", HEADING))}}
PRACTICE = dict(starts=range(64, 961, 64), steps=32, kinds=("by itself", "told its place"))
PUBLISHED = dict(starts=(499,), steps=500, kinds=tuple(KINDS)[:4])
PLANS = dict(practice=PRACTICE, published=PUBLISHED, short={**PUBLISHED, "starts": (255,), "steps": 64}, sources={**PUBLISHED, "steps": 250, "kinds": ("told its place", *tuple(KINDS)[4:14])},
             evidence={**PUBLISHED, "kinds": tuple(KINDS)[14:]}, practice_evidence={**PRACTICE, "kinds": tuple(k for k in KINDS if k.startswith("by itself, files"))})


class Recorded:
    """n mazes side by side, as they were played."""

    def __init__(self, eps, dev):
        from dream import D, SP, torch
        f, self.dev, self.SP = [D.episode_fields(e) for e in eps], dev, SP
        put = lambda k: torch.stack([q[k] for q in f])
        self.frames, self.commands, self.places, self.asked = put("observations"), put("actions_taken").long(), put("geometry"), put("asked")
        self.rewards = torch.nn.functional.pad(put("rewards").float(), (1, 0))                    # (the reward that comes with each frame)
        raw = [(np.load(RAW / f"raw-{int(e.key.split(':')[1]):05d}.npz"), e.key.split(":")[2]) for e in eps]
        self.cam, self.rot, self.shown = (np.stack([z[f"{j}_{k}"] for z, j in raw]) for k in ("cam", "rot", "shown"))
        self.rot, self.layout = self.rot.reshape(*self.rot.shape[:2], 3, 3), [z[f"{j}_layout"] for z, j in raw]

    def camera(self, t):
        return self.cam[:, t], self.rot[:, t]

    def motion(self, t):
        return self.SP.motion(self.places[:, t]).double().numpy()

    def frame(self, t):
        return self.frames[:, t].to(self.dev)

    def senses(self, t):
        """What a real step gives: the picture, the reward, the camera, its geometry, the colour asked for."""
        return self.frame(t), self.rewards[:, t].to(self.dev), self.camera(t), self.places[:, t].to(self.dev), self.asked[:, t].to(self.dev)


def likeness(x, y):
    """SSIM of pictures [n, H, W, 3] from 0 to 1 (Wang et al. 2004: a Gaussian window of 11 pixels, 1.5 wide) [n]."""
    import torch.nn.functional as F
    g = (-(x.new_tensor(range(-5, 6)) ** 2) / (2 * 1.5 ** 2)).exp()
    g = (g[:, None] * g / g.sum() ** 2).expand(3, 1, 11, 11)
    blur = lambda z: F.conv2d(z.movedim(-1, 1), g, groups=3)
    a, b = blur(x), blur(y)
    va, vb, ab = blur(x * x) - a * a, blur(y * y) - b * b, blur(x * y) - a * b
    return (((2 * a * b + .01 ** 2) * (2 * ab + .03 ** 2)) / ((a * a + b * b + .01 ** 2) * (va + vb + .03 ** 2))).mean((1, 2, 3))


def against(picture, rec, t):
    """A picture beside the real frame t: the mean squared error [n], the same where a thing stands (nan: none in view), and the likeness."""
    import torch
    true, on = rec.frame(t)[..., :3].float() / 255, torch.as_tensor(rec.shown[:, t] > 0, device=rec.dev)
    off = (picture - true).square().mean(-1)
    return off.mean((1, 2)), torch.where(on, off, 0.).sum((1, 2)) / on.sum((1, 2)).clamp(min=1).where(on.any(2).any(1), torch.nan), likeness(picture, true)


def measured(got, camera, rec, t):
    """A dreamt frame against what was really there at step t: numbers [n] by name."""
    at, rot = camera
    yaw = lambda r: np.arctan2(-r[:, 1, 2], -r[:, 0, 2])
    square = np.floor(at[:, :2] / SQUARE + np.array([[len(q) / 2] for q in rec.layout])).astype(int)                             # (column, row)
    out = dict(off=np.linalg.norm((at - rec.cam[:, t])[:, :2], axis=1), turned=np.degrees(np.abs((yaw(rot) - yaw(rec.rot[:, t]) + np.pi) % (2 * np.pi) - np.pi)),
               walled=np.array([not ((0 <= q) & (q < len(m))).all() or m[q[1], q[0]] == 0 for q, m in zip(square, rec.layout)], float), chance=got.get("chance"), paid=got.get("paid"))
    for k in ("drawn", "expected"):
        if k not in got:
            continue
        out[f"{k} error"], out[f"{k} error on things"], out[f"{k} likeness"] = against(got[k], rec, t)
    return {k: v for k, v in out.items() if v is not None}


def follow(model, cfg, eps, seed, starts, steps, kinds):
    """The mazes eps lived side by side as they were played; at each of `starts`, a dream of each kind goes on from there -> {kind: numbers by name [starts, steps, n]}, and the pictures of the first few. Beside them:
    two ways of knowing nothing (the last picture held still, the average of what was watched); and, if there is one start only, what it foresees one step ahead when it never stops seeing."""
    from dream import Life
    rec, awake, n = Recorded(eps, model.belief.memory_out.weight.device), len(starts) == 1, len(eps)
    life, rows, films, watched = Life(model, cfg, n, 1001, seed), {}, {}, 0
    keep = lambda kind, start, row: rows.setdefault(kind, {}).setdefault(start, []).append({k: np.asarray(v.float().cpu() if hasattr(v, "cpu") else v, np.float32) for k, v in row.items()})
    film = lambda kind, x: films.setdefault(kind, []).append((x[:FILM] * 255).round().byte().cpu().numpy())
    for t in range(starts[-1] + 1 + steps * awake):
        got = life.see(*rec.senses(t), foresee=t > starts[-1])
        watched = watched + rec.frame(t)[..., :3].float() / 255
        if got:
            keep("awake, one step ahead", starts[0], measured(got, rec.camera(t), rec, t))
        for kind in kinds if t in starts else ():
            told, another, lived = KINDS[kind]
            z = life.fork(steps, 1000 * seed + t, *((), True) if lived == DOUBTED else (lived,))
            if another:
                z.recall(np.roll(np.arange(n), 1))
            for u in range(t + 1, t + steps + 1):
                z.act(rec.commands[:, u - 1].to(rec.dev))
                got = z.dream(rec.asked[:, t].to(rec.dev), **told(rec, u))                 # (asked for the same thing to the end: the recorded instruction changes when the player is paid, and would tell)
                keep(kind, t, measured(got, z.camera, rec, u))
                if t == starts[0]:
                    film(kind, got["drawn"])
        if t in starts:                                                  # what could be known at all: each view drawn in one jump from here, without dreaming the way there
            z = life.fork(1, 1000 * seed + t)
            z.act(rec.commands[:, t].to(rec.dev))
            for u in range(t + 1, t + steps + 1):
                keep(JUMP, t, measured(dict(expected=z.imagine(rec.places[:, u].to(rec.dev))), rec.camera(u), rec, u))
        for name, picture in (("the last picture, held still", rec.frame(t)[..., :3].float() / 255), ("the average of what it watched", watched / (t + 1))) if t in starts else ():
            for u in range(t + 1, t + steps + 1):
                keep(name, t, dict(zip(("expected error", "expected error on things", "expected likeness"), against(picture, rec, u))))
        if t < 1000:
            life.act(rec.commands[:, t].to(rec.dev))
    for u in range(starts[0] + 1, starts[0] + 1 + steps):
        film("really", rec.frame(u)[..., :3].float() / 255)
    whole = {kind: {k: np.stack([[r[k] for r in q[t]] for t in starts]) for k in q[starts[0]][0]} for kind, q in rows.items()}
    span = np.array([range(t + 1, t + steps + 1) for t in starts])
    whole["really"] = dict(paid=rec.rewards.numpy().T[span], moved=np.linalg.norm(np.diff(rec.cam[..., :2], axis=1, prepend=np.nan), axis=-1).T[span])
    return whole, films


def read(how, checkpoint, to, few=None, beside=24):
    from dream import D, M, TR, torch
    TR.pin_kernels()                                                     # (two readings then agree to the last bit)
    ck, plan, tic, saved = torch.load(checkpoint, weights_only=False, map_location="cpu", mmap=True), PLANS[how], time.time(), []
    model = M.M0(ck["cfg"]).to("cuda").eval().requires_grad_(False)
    model.load_state_dict(ck["model"])
    for n, group in ((n, [e for e in D.load_split(ck["cfg"])["dev"] if size(e) == n][:few and int(few)]) for n in ((9, 15) if how.startswith("practice") else (9,))):
        for a in range(0, len(group), beside):
            saved.append((group[a:a + beside], *follow(model, ck["cfg"], group[a:a + beside], 1 + a + n, **plan)))
            print(f"{n} x {n}: {a + len(saved[-1][0])} mazes, {time.time() - tic:.0f} s, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
    save(to, saved, plan["starts"])
    table(to)


def size(e):
    """A maze's width: three things in the small ones, six in the large."""
    with np.load(RAW / f"raw-{int(e.key.split(':')[1]):05d}.npz") as z:
        return int(z[f"{e.key.split(':')[2]}_size"])


def save(to, saved, starts):
    """saved: [(mazes, their numbers, their pictures)]. The pictures: the first mazes' alone."""
    numbers = {f"{kind}|{k}": np.concatenate([w[kind][k] for _, w, _ in saved], -1) for kind in saved[0][1] for k in saved[0][1][kind]}
    np.savez_compressed(to, **numbers, mazes=np.array([e.key for q, *_ in saved for e in q]), size=np.array([size(e) for q, *_ in saved for e in q]), starts=np.array(list(starts)),
                        **{f"film|{k}": np.stack(v) for k, v in saved[0][2].items()})


def share(on, among):
    """How often `on` among the moments `among` [starts, .., n]: with its 95% interval, whole mazes drawn again, and how many moments."""
    a, b = ((q & among).reshape(-1, q.shape[-1]).sum(0).astype(float) for q in (on, among))
    i = np.random.default_rng(0).integers(len(a), size=(4000, len(a)))
    return a.sum() / max(b.sum(), 1), *np.percentile(a[i].sum(1) / np.maximum(b[i].sum(1), 1), [2.5, 97.5]), int(b.sum())


def mean(x):
    """The mean of x [.., n], a maze's own mean first, with its 95% interval, whole mazes drawn again."""
    x = np.nanmean(x.reshape(-1, x.shape[-1]), 0)
    x = x[np.isfinite(x)]
    return x.mean(), *np.percentile(x[np.random.default_rng(0).integers(len(x), size=(4000, len(x)))].mean(1), [2.5, 97.5])


def table(path):
    z = {tuple(k.split("|")): v for k, v in np.load(path).items()}
    (published if len(z["starts",]) == 1 else practice)(z, z["really", "paid"].shape[1], z["size",])


def show(r, by=1, digits=1):
    return f"{by * r[0]:.{digits}f} [{by * r[1]:.{digits}f}, {by * r[2]:.{digits}f}]"


def decibels(x):
    return -10 * np.log10(np.maximum(x, 1e-10))


def published(z, steps, size):
    rows = [(f"{kind}, {what}", kind, what) for kind in dict.fromkeys(k[0] for k in z if len(k) == 2) for what in ("expected", "drawn") if (kind, f"{what} error") in z]
    spans = [(a, min(b, steps)) for a, b in ((0, steps), (0, 64), (64, 250), (250, 500)) if a < steps]
    print(f"{len(size)} mazes, {z['starts',][0] + 1} steps watched, {steps} imagined. PSNR in decibels, over the steps:\n{'':48s}" + "".join(f"{f'{a + 1} to {b}':>20s}" for a, b in spans))
    for name, kind, what in rows:
        print(f"{name:48s}" + "".join(f"{show(mean(decibels(z[kind, f'{what} error'][:, a:b]))):>20s}" for a, b in spans))
    print(f"\n{'Over all of them':48s}{'error':>10s}{'on things':>12s}{'SSIM':>8s}")
    for name, kind, what in rows:
        print(f"{name:48s}{mean(z[kind, f'{what} error'])[0]:10.4f}{mean(z[kind, f'{what} error on things'])[0]:12.4f}{mean(z[kind, f'{what} likeness'])[0]:8.3f}")
    for kind in [k for k in KINDS if (k, "off") in z and KINDS[k][0] is not PLACE]:
        print(f"\n{kind}: in the middle maze, the body is off by " + ", ".join(f"{np.median(z[kind, 'off'][:, h - 1]):.2f} m after {h}" for h in (64, 250, 500) if h <= steps) + f"; it stands in a wall in {100 * z[kind, 'walled'].mean():.1f}% of the steps", end="")
    print()
    if ("told its place, another maze's memory", "off") in z:
        own, other = (decibels(z[f"told its place{k}", "expected error"]) for k in ("", ", another maze's memory"))
        print("Its own memory instead of another maze's is worth", show(mean(own - other), digits=2), "decibels")


def practice(z, steps, size):
    marks, all_ = [h for h in (1, 8, 15, 32) if h <= steps], lambda x: np.ones(x.shape, bool)
    kinds = list(dict.fromkeys(k[0] for k in z if k[-1] == "expected error"))
    first = lambda paid, h: np.where((paid[:, :h] > .5).any(1), (paid[:, :h] > .5).argmax(1), 999)      # (the step of the first payment)
    print(f"{len(size)} mazes, {len(z['starts',])} dreams in each, {steps} steps long; the player really went " + ", ".join(f"{np.median(np.nansum(z['really', 'moved'][:, :h], 1)):.1f} m in {h}" for h in marks))
    for kind in [k for k in kinds if (k, "paid") in z]:
        off, turned, walled = (z[kind, k] for k in ("off", "turned", "walled"))
        print(kind)
        for h in marks:
            o, d = off[:, h - 1], turned[:, h - 1]
            print(f"  after {h:2d} steps: the body within half a metre in {show(share(o < .5, all_(o)), 100)}% of the dreams; metres off, the middle dream {np.median(o):.3f}, one in ten over {np.percentile(o, 90):.2f}; "
                  f"degrees {np.median(d):.2f}, {np.percentile(d, 90):.1f}")
        print("  in a wall: " + ", ".join(f"{show(share(q > 0, all_(q)), 100, 2)}% of the first {h} steps" for h in marks[-2:] for q in [walled[:, :h]]))
        for h in marks[-2:]:
            real, got = first(z["really", "paid"], h), first(z[kind, "paid"], h)
            hit, false = share(np.abs(got - real) <= 2, real < 999), share(got < 999, real == 999)
            print(f"  {h} steps: paid when it should be (within two steps) in {show(hit, 100)}% of {hit[3]} dreams; when it shouldn't, in {show(false, 100)}% of {false[3]}")
    for n in np.unique(size):
        print(f"{n} x {n}, PSNR of the expected picture after {', '.join(map(str, marks))} steps: " + "; ".join(
              f"{kind} " + ", ".join(f"{decibels(z[kind, 'expected error'][:, h - 1][:, size == n]).mean():.1f}" for h in marks) for kind in kinds))


def film(path, to, side=4, a_second=8):
    """A row per kind of dream, a column per maze, `a_second` steps a second; every picture `side` times larger."""
    from PIL import Image, ImageDraw
    z = np.load(path)
    rows = {k.split("|")[1]: z[k] for k in ("film|really", "film|told its place", "film|told its heading", "film|by itself") if k in z}
    steps, n, h, w, _ = rows["really"].shape
    left, wide, high = 130, w * side + 6, h * side + 6
    size = left + n * wide, len(rows) * high + 20
    size = tuple(x + x % 2 for x in size)
    with subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(a_second), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", to], stdin=subprocess.PIPE) as out:
        for t in range(steps):
            page = Image.new("RGB", size, (24, 24, 24))
            pen = ImageDraw.Draw(page)
            pen.text((8, size[1] - 16), f"step {t + 1} with its eyes closed", (230, 230, 230))
            for i, (name, pictures) in enumerate(rows.items()):
                pen.text((8, i * high + high // 2), name, (230, 230, 230))
                for j in range(n):
                    page.paste(Image.fromarray(pictures[t, j]).resize((w * side, h * side), Image.NEAREST), (left + j * wide, i * high + 3))
            out.stdin.write(page.tobytes())


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    dict(table=table, film=film)[what](*args) if what in ("table", "film") else read(what, *args)
