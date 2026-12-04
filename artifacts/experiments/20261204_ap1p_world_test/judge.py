"""The judge of a Pac-Man world: what the game's own rules say must hold on any frame sequence, read off the pixels.
Every reading is taken on the real frames (where the logged score, lives, level and game state give the truth), on the
teacher-forced decode (the decoder's ceiling) and on the dreams.

Geometry and rules from the remake's source (masonicGIT/pacman src/maps.js mapPacman, Map.js isFloorTile / getTile,
Player.js steer / step; colours actors.js, sprites.js): the arcade screen is 28 x 36 tiles of 8 px, padded to 288 x 288
(32 px of black either side); rows 3-33 are the maze. A held key turns Pac-Man at once when the next tile that way is
floor; otherwise he keeps his direction and stops at mid-tile facing a wall.
"""
import numpy as np
import cv2

PAD, TILE = 32, 8
MAZE = ("____________________________" "____________________________" "____________________________"
        "||||||||||||||||||||||||||||" "|............||............|" "|.||||.|||||.||.|||||.||||.|"
        "|o||||.|||||.||.|||||.||||o|" "|.||||.|||||.||.|||||.||||.|" "|..........................|"
        "|.||||.||.||||||||.||.||||.|" "|.||||.||.||||||||.||.||||.|" "|......||....||....||......|"
        "||||||.||||| || |||||.||||||" "_____|.||||| || |||||.|_____" "_____|.||          ||.|_____"
        "_____|.|| |||--||| ||.|_____" "||||||.|| |______| ||.||||||" "      .   |______|   .      "
        "||||||.|| |______| ||.||||||" "_____|.|| |||||||| ||.|_____" "_____|.||          ||.|_____"
        "_____|.|| |||||||| ||.|_____" "||||||.|| |||||||| ||.||||||" "|............||............|"
        "|.||||.|||||.||.|||||.||||.|" "|.||||.|||||.||.|||||.||||.|" "|o..||.......  .......||..o|"
        "|||.||.||.||||||||.||.||.|||" "|||.||.||.||||||||.||.||.|||" "|......||....||....||......|"
        "|.||||||||||.||.||||||||||.|" "|.||||||||||.||.||||||||||.|" "|..........................|"
        "||||||||||||||||||||||||||||" "____________________________" "____________________________")
GRID = np.array(list(MAZE)).reshape(36, 28)
FLOOR = np.isin(GRID, list(' .o'))
DOTS, ENERGIZERS = np.argwhere(GRID == '.'), np.argwhere(GRID == 'o')
TUNNEL_ROW = 17
DIRS = {1: (0, -1), 2: (-1, 0), 3: (0, 1), 4: (1, 0)}                 # keys: 1 up, 2 left, 3 down, 4 right (dx, dy)
REVERSE = {1: 3, 2: 4, 3: 1, 4: 2}
COLOURS = {'pacman': (255, 255, 0), 'blinky': (255, 0, 0), 'pinky': (255, 184, 255), 'inky': (0, 255, 255),
           'clyde': (255, 184, 81), 'scared': (33, 33, 255), 'pellet': (255, 184, 174)}


def floor(col, row):
    if 0 <= row < 36 and (0 <= col < 28 or row == TUNNEL_ROW):
        return bool(FLOOR[row, col % 28])
    return False


def yellow(frame, tol=70):
    """Pac-Man's colour within tol of (255, 255, 0), over the maze rows and the arcade columns."""
    f = frame[24:272, PAD:PAD + 224].astype(np.int16)
    return (np.abs(f - np.array(COLOURS['pacman'], np.int16)).max(-1) <= tol).astype(np.uint8)


def pacman(frame, min_area=40):
    """The largest yellow component of at least min_area px -> (x, y) bbox centre in frame px, area; or None."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(yellow(frame), connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, a = stats[i]
    if a < min_area:
        return None
    return PAD + x + w / 2, 24 + y + h / 2, int(a)


def tile_of(x, y):
    return int((x - PAD) // TILE), int(y // TILE)


PELLETS = np.concatenate([DOTS, ENERGIZERS])                         # 240 dots, then the 4 energizers
SPOT = (3, 2)                                                        # a dot's centre pixel in its tile (real frames)
GHOSTS = ('blinky', 'pinky', 'inky', 'clyde')
CELL = 32


def near(x, colour, tol):
    return (np.abs(x.astype(np.int16) - np.array(colour, np.int16)).max(-1) <= tol)


def blobs(mask, min_area, x0=0, y0=0):
    """Connected components of at least min_area px -> [(x, y) bbox centre in frame px, area]."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(x0 + x + w / 2, y0 + y + h / 2, a) for x, y, w, h, a in st[1:] if a >= min_area]


def pellet_states(f):
    """[244] int8: 1 present (the pellet colour at the spot and, for a dot, the ring of 2 px around its 3 x 3 spot
    black), 0 absent (that 5 x 5 neighbourhood black), -1 covered (anything else: a sprite over the dot; its
    anti-aliased edges can pass for the pellet colour, its black gaps for an eaten dot). The neighbourhood stays inside
    the tile's rows 1-5 and columns 0-4: an energizer's disk bleeds into its neighbours' tile edges."""
    r, c = PELLETS[:, 0] * TILE, PAD + PELLETS[:, 1] * TILE
    a = np.arange(-2, 3)
    hood = f[(r + SPOT[0])[:, None, None] + a[:, None], (c + SPOT[1])[:, None, None] + a[None, :]].max(-1)   # [244, 5, 5]
    ring = hood.copy()
    ring[:240, 1:4, 1:4] = 0
    ring[240:] = 0                                                       # an energizer fills its neighbourhood
    spot = f[r + SPOT[0], c + SPOT[1]]
    present = near(spot, COLOURS['pellet'], 70) & (ring.max((1, 2)) < 50)
    return np.where(present, 1, np.where(hood.max((1, 2)) < 50, 0, -1)).astype(np.int8)


def score_tiles(f):
    """The score line's 7 tiles (tile row 1, columns 0-6) as grey [7, 64]."""
    return f[8:16, PAD:PAD + 56].max(-1).reshape(8, 7, 8).transpose(1, 0, 2).reshape(7, 64).astype(np.float32)


def read_score(f, templates):
    """Nearest template per tile (0-9, 10 blank) -> the integer, or -1 when the digits do not form a number."""
    d = ((score_tiles(f)[:, None] - templates[None]) ** 2).sum(-1).argmin(-1)
    s = ''.join('' if x == 10 else str(x) for x in d)
    digits = [x for x in d if x != 10]
    ok = s and all(x != 10 for x in d[len(d) - len(s):])                # right-aligned, no gaps
    return int(s) if ok else -1


SPRITES = ('pacman', *GHOSTS, 'scared')
MIN_AREA = {'pacman': 40, 'blinky': 30, 'pinky': 30, 'inky': 30, 'clyde': 30, 'scared': 30}
TOL = {'pacman': 70, 'blinky': 40, 'pinky': 40, 'inky': 40, 'clyde': 40, 'scared': 40}


def features(frames, ref):
    """Per frame of one stream: pellet states, READY! shown, lives icons, the score read, the maze walls' error, and
    the sprites' blobs in the maze rows (up to 4 per kind, largest first, (x, y, area); NaN when absent): Pac-Man's
    yellow (>= 40 px), each ghost colour and the frightened blue off the walls (>= 30 px)."""
    n = len(frames)
    out = {'pellets': np.zeros((n, len(PELLETS)), np.int8), 'ready': np.zeros(n, bool), 'lives': np.zeros(n, np.int8),
           'score': np.zeros(n, np.int64), 'wall_err': np.zeros(n, np.float32)}
    for k in SPRITES:
        out[k] = np.full((n, 4, 3), np.nan, np.float32)
    wall = ref['wall']
    off = ~wall[24:272, PAD:PAD + 224]
    for t, f in enumerate(frames):
        out['pellets'][t] = pellet_states(f)
        out['ready'][t] = near(f[160:168, 121:165], COLOURS['pacman'], 70).any(0).sum() >= 30
        out['lives'][t] = len(blobs(near(f[272:288, PAD:PAD + 80], COLOURS['pacman'], 70), 30))
        out['score'][t] = read_score(f, ref['digits'])
        out['wall_err'][t] = (np.abs(f[wall].astype(np.int16) - ref['image'][wall]).max(-1) > 64).mean()
        maze = f[24:272, PAD:PAD + 224]
        for k in SPRITES:
            m = near(maze, COLOURS[k], TOL[k])
            b = sorted(blobs(m & off if k == 'scared' else m, MIN_AREA[k], PAD, 24), key=lambda x: -x[2])[:4]
            if b:
                out[k][t, :len(b)] = b
    return out


def in_window(xy, looks):
    """Blob centres [n, k, 2] (x, y) and looks [n, 2] (row, col cell centres) -> inside the 3 x 3-cell window [n, k]."""
    r0, c0 = ((looks - 1) * CELL)[:, None, 0], ((looks - 1) * CELL)[:, None, 1]
    x, y = xy[..., 0], xy[..., 1]
    return (y >= r0) & (y < r0 + 3 * CELL) & (x >= c0) & (x < c0 + 3 * CELL)


def truth(fields):
    """A real game's logged per-frame score (the rewards' sum from 0), lives, level and state."""
    return {'score': np.r_[0, np.cumsum(fields['rewards'].numpy())].astype(np.int64), 'lives': fields['lives'].numpy(),
            'level': fields['level'].numpy(), 'state': fields['game_state'].numpy()}


def reference(eps, frames_of, fields_of, games=8):
    """From TRAIN games (none of the judged DEV games): the static maze image (per-pixel median of 50 play frames per
    game, level-1 games), the wall mask (blue-dominant pixels of it in the maze rows) and the score digits' templates
    (each tile's mean grey by the logged score's right-aligned digit; '00' at zero; 10 = blank)."""
    pick, imgs, tiles = [], [], [[] for _ in range(11)]
    for e in eps:
        f = fields_of(e)
        if int(f['level'][0]) == 1 and e.T > 2000:
            pick.append(e)
        if len(pick) == games:
            break
    rng = np.random.default_rng(0)
    for e in pick:
        tr = truth(fields_of(e))
        fr = frames_of(e, 0, e.T)
        play = np.flatnonzero((tr['state'] == 0) & (tr['level'] == 1))
        imgs.append(fr[rng.choice(play, 50, replace=False)])
        for t in rng.choice(len(fr), 400, replace=False):
            s = tr['score'][t]
            txt = ('00' if s == 0 else str(s)).rjust(7)
            for j, ch in enumerate(txt):
                tiles[10 if ch == ' ' else int(ch)].append(score_tiles(fr[t])[j])
    image = np.median(np.concatenate(imgs), 0).astype(np.int16)
    b = image[..., 2]
    wall = (b >= 60) & (b - image[..., :2].max(-1) >= 40)
    wall[:24], wall[272:] = False, False
    digits = np.stack([np.mean(x, 0) if x else np.full(64, 1e6, np.float32) for x in tiles]).astype(np.float32)
    return {'image': image, 'wall': wall, 'digits': digits, 'counts': np.array([len(x) for x in tiles])}


class Walker:
    """The corpus's walker player (generator worker.js `walk`, react 1, no slips): keep going along a corridor (0.97),
    otherwise a random open direction, reversing with probability 0.1; reads Pac-Man's tile off the frame. Without a
    Pac-Man on the frame or an open tile, the last key is held."""

    def __init__(self, n, seed):
        self.rng = np.random.default_rng(seed)
        self.n = n

    def __call__(self, frames, last):
        out = np.array(last, np.int64)
        for i, f in enumerate(frames):
            p = pacman(f)
            if p is None:
                if out[i] == 0:
                    out[i] = 1 + int(self.rng.integers(4))
                continue
            c, r = tile_of(p[0], p[1])
            opts = [k for k, (dx, dy) in DIRS.items() if floor(c + dx, r + dy)]
            if not opts:
                continue
            cur = int(last[i])
            if cur in opts and len(opts) <= 2 and self.rng.random() < 0.97:
                continue
            pool = [k for k in opts if k != REVERSE.get(cur) or self.rng.random() < 0.1] or opts
            out[i] = pool[int(self.rng.integers(len(pool)))]
        return out
