"""Save only the sensor channels used by the learner.
Window draws are coalesced *within* a life so queue permutations never cross them.
This is a substitution at the read boundary. No on-disk re-encoding.
"""

import time
import contextlib
import json
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import local
from runtime import D, configuration, check

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
HERE = Path(__file__).resolve().parent


def read_into(out, episodes, row):
    for z, frame in enumerate(row):
        if frame is not None:
            break
    else:
        return
    while z < len(row):
        e, uid, a = row[z][:3]
        end = z + 1
        while end < len(row) and row[end] is not None and row[end][:2] == (e, uid):
            end += 1
        n = end - z
        j = slice(z, end)
        sl = slice(a, a + n)
        assert row[end - 1][2] == a + n - 1
        ep = episodes[e]
        fields = D.episode_fields(ep)
        s = fields["observations"][sl].numpy()
        assert s.flags.c_contiguous and s.shape == (n, 63, 63, 4)
        # cvtColor keeps the input channel order here. Discard the fourth byte.
        dst = out["frames"][j].reshape(-1, 63, 3)
        temp = cv2.cvtColor(s.reshape(-1, 63, 4), cv2.COLOR_RGBA2RGB, dst=dst)
        assert np.shares_memory(dst, temp)
        ts = np.arange(a, a + n)
        command = fields["actions_taken"].numpy()
        last = ep.T
        na = min(n, last - a)
        out["action"][z : z + na] = command[a : a + na]
        t0 = 0 if a else 1
        v = slice(z + t0, end)
        prior = slice(a + t0 - 1, a + n - 1)
        out["prev_action"][v] = command[prior]
        out["reward"][v] = fields["rewards"][prior].numpy()
        out["terminated"][v] = fields["terminated"][prior].numpy()
        out["first"][z] = a == 0
        out["world"][j] = uid
        out["episode"][j] = uid * D.LIVES + ep.life
        out["valid"][j] = True
        out["fixation"][j] = [r[3:5] for r in row[j]]
        out["ts"][j] = ts
        out["felt"][j, :3] = fields["geometry"][sl, -3:].numpy()
        out["felt"][j, 3:] = fields["asked"][sl].numpy()
        z = end


def packed(self, steps):
    assert self.prefix == 8 and steps > 0
    n, T = len(self.cur), self.prefix + steps
    shape = (n, T)
    out = dict(
        frames=np.zeros((*shape, 63, 63, 3), np.uint8),
        action=np.zeros(shape, np.int64),
        prev_action=np.full(shape, -1, np.int64),
        reward=np.zeros(shape, np.float32),
        terminated=np.zeros(shape, bool),
        first=np.zeros(shape, bool),
        episode=np.zeros(shape, np.int64),
        valid=np.zeros(shape, bool),
        fixation=np.ones((*shape, 2), np.int64),
        ts=np.zeros(shape, np.int64),
        world=np.full(shape, -1, np.int64),
        felt=np.zeros((*shape, 6), np.float32),
    )
    for i in range(n):
        new = []
        while len(new) < steps:
            (w, uid), (life, t) = self.cur[i], self.at[i]
            lives = self.pools[self.pool[i]][w]
            episode = lives[life]
            last = self.eps[episode].T
            take = min(steps - len(new), last + 1 - t)
            fixation = D.fixation_prior(self.rng, (take,)).tolist()
            new.extend((episode, uid, t + offset, r, c) for offset, (r, c) in enumerate(fixation))
            if t + take <= last:
                self.at[i] = life, t + take
            elif life + 1 < len(lives):
                self.at[i] = life + 1, 0
            else:
                self.cur[i], self.at[i] = self._pull(self.pool[i]), (0, 0)
        prior = self.hist[i]
        read_into(
            {k: v[i] for k, v in out.items()}, self.eps, [None] * (self.prefix - len(prior)) + prior + new
        )
        self.hist[i] = new[-self.prefix :] if len(new) >= self.prefix else (prior + new)[-self.prefix :]
    return out


def select(data):
    assert "position" not in data and data["frames"].shape[-1] == 3
    return dict(data)


@contextlib.contextmanager
def use():
    import session as S

    with patch.object(D.Streams, "next", packed), patch.object(S, "chunk_map", select):
        yield


def main():
    check()
    eps = D.load_split(configuration())["train"][:32]
    x, y = (D.Streams(eps, 16, 8, seed=9, sensor=None) for _ in range(2))
    measures = {64: [], 256: []}
    compared = 0
    for j, n in enumerate([64] * 8 + [256] * 12 + [64] * 6):
        pair = []

        def reference():
            return local.chunk_map(x.next(n))

        def changed():
            return packed(y, n)

        for f in [changed, reference] if j % 2 else [reference, changed]:
            start = time.perf_counter()
            dat = f()
            pair.append((dat, time.perf_counter() - start))
        if j % 2:
            pair.reverse()
        a, b = pair[0][0], pair[1][0]
        assert x.state() == y.state()
        assert a.keys() == b.keys()
        for k in a:
            assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]), k
        compared += n * 16
        if j not in (0, 8):
            measures[n].append([q[1] for q in pair])
        if j == 11:
            w = D.Streams(eps, 16, 8, seed=1, sensor=None)
            w.load_state(y.state())
            y = w
        del pair, a, b, dat
    timecost = {k: np.median(v, axis=0).tolist() for k, v in measures.items()}
    print(compared, x.uid, timecost)
    (HERE / "reader_times.json").write_text(
        json.dumps(dict(checked=compared, started=x.uid, both=timecost, timing=measures), indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
