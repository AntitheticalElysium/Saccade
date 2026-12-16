from .common import C, log, save, guard, np
from saccade.predictive_eye import TRACE


def run():
    guard()
    cfg = C.ckpt(10)["cfg"]
    ep = C.D.load_split(cfg)["train"]
    streams = C.D.Streams(ep, 16, 8, seed=1)
    tape = np.memmap(C.W / "predictive_gaze.bin", dtype=TRACE, mode="r")
    length = np.bincount(tape["episode"])
    start = np.r_[0, length.cumsum()[:-1]]
    looks = np.empty(len(tape), np.uint8)
    ix = np.full(len(ep), -1)
    at = 0
    for step in range(15625):
        n = 64 if step < 12500 else 256
        r = tape[at : at + 16 * n].reshape(16, n)
        for lane in range(16):
            j = 0
            while j < n:
                (e, uid), t = streams.cur[lane], streams.t[lane]
                count = min(n - j, ep[e].T + 1 - t)
                xy = C.D.fixation_prior(streams.rng, (count,))
                part = r[lane, j : j + count]
                assert (
                    (part["episode"] == uid).all()
                    and part["time"][0] == t
                    and part["time"][-1] == t + count - 1
                )
                if at < 5120000:
                    assert ((xy[:, 0] - 1) * 7 + xy[:, 1] - 1 == part["window"]).all()
                if at >= 15360000 and not t and length[uid] == ep[e].T + 1:
                    ix[e] = start[uid]
                looks[start[uid] + t : start[uid] + t + count] = part["window"]
                j += count
                streams.t[lane] += count
                if streams.t[lane] > ep[e].T:
                    streams.cur[lane], streams.t[lane] = streams._pull(), 0
        at += 16 * n
    assert at == len(tape)
    log("complete games", int((ix >= 0).sum()), len(ep))
    save("tape", offset=ix, window=looks)


if __name__ == "__main__":
    run()
