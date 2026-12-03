"""A candidate's frames through Saccade's senses at a given frame size S (9 x 9 cells of S / 9 px): the frame padded to a
square on black and resized, its periphery (each cell pooled to 3 x 3 and rounded, as Perception does, then shown at
full size) and one glimpse (the 3 x 3-cell window at the centre, full resolution). python senses.py OUT.png S frame..."""
import sys

import cv2
import numpy as np


def square(raw):
    h, w = raw.shape[:2]
    n = max(h, w)
    out = np.zeros((n, n, 3), np.uint8)
    out[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = raw[..., :3]
    return out


def periphery(f, acuity=3):
    S = f.shape[0]
    c = S // 9
    cells = f.reshape(9, c, 9, c, 3).transpose(0, 2, 1, 3, 4).astype(np.float32)
    pooled = np.stack([[np.round(cv2.resize(cells[i, j], (acuity, acuity), interpolation=cv2.INTER_AREA))
                        for j in range(9)] for i in range(9)])
    up = np.stack([[cv2.resize(pooled[i, j], (c, c), interpolation=cv2.INTER_NEAREST) for j in range(9)] for i in range(9)])
    return up.transpose(0, 2, 1, 3, 4).reshape(S, S, 3).clip(0, 255).astype(np.uint8)


def panel(raw, S, show=378):
    f = cv2.resize(square(raw), (S, S), interpolation=cv2.INTER_AREA)
    per = periphery(f)
    c = S // 9
    fov = per.copy()
    fov[3 * c:6 * c, 3 * c:6 * c] = f[3 * c:6 * c, 3 * c:6 * c]
    big = lambda x: cv2.resize(x, (show, show), interpolation=cv2.INTER_NEAREST)
    gap = np.full((show, 6, 3), 255, np.uint8)
    return np.concatenate([big(f), gap, big(per), gap, big(fov)], 1)


if __name__ == '__main__':
    out, S, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    rows = [panel(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), S) for p in files]
    rows = [np.pad(r, ((0, 6), (0, 0), (0, 0)), constant_values=255) for r in rows]
    cv2.imwrite(out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
