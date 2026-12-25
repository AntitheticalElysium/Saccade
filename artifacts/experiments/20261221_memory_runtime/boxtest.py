"""Approximation screen on the measured camera and TRAIN-calibrated interval, no model edits."""

from common import *


def test():
    x = torch.load(RUN / "joint/final.pt", weights_only=False, map_location="cpu", mmap=True)
    head = Vision(2)
    head.load_state_dict({k[7:]: v for k, v in x["m"].items() if k.startswith("visual.")})
    diff = layout.OFF[None] - layout.OFF[:, None]
    cal = 5 * (R.CAL[diff[:, :, 0] + 63, diff[:, :, 1] + 63, np.arange(N)[None]] - 0.8)
    age = torch.arange(1, 5001).float().log()
    sm = np.quantile(cal, [0, 0.01, 0.5, 0.99, 1])

    def clock(tm, s):
        return (
            head.clock(torch.stack(torch.broadcast_tensors(tm, torch.as_tensor(s, dtype=torch.float32)), 2))
            .detach()
            .numpy()
        )

    truth = clock(age[:, None], sm[None])

    def stats(a, b):
        return dict(relative=float(np.linalg.norm(a - b) / np.linalg.norm(b)), max=float(abs(a - b).max()))

    r = {}
    for d, e in ((4, 2), (6, 2), (8, 3), (10, 6), (12, 4), (16, 8)):

        def interpolation(n):
            z = np.cos((np.arange(n) + 0.5) * np.pi / n)
            y = np.polynomial.chebyshev.chebvander(z, n - 1)
            return torch.tensor(
                (1 + z) * math.log(5000) / 2, dtype=torch.float32
            ), np.polynomial.chebyshev.chebvander(
                2 * age.numpy() / math.log(5000) - 1, n - 1
            ) @ np.linalg.inv(y)

        t, coef = interpolation(d)
        u, deriv = interpolation(e)
        ref = clock(t[:, None], 0.99)[:, 0]
        slope = (clock(u[:, None], 1.0)[:, 0] - clock(u[:, None], 0.94)[:, 0]) / 0.06
        approx = (coef @ ref)[:, None, :] + (sm - 0.99)[None, :, None] * (deriv @ slope)[:, None, :]
        r[str(d) + "," + str(e)] = stats(approx, truth)
    r["range"] = [float(cal.min()), float(cal.max())]
    print(r)
    save("clock_approx", r)


if __name__ == "__main__":
    test()
