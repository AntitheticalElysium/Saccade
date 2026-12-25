"""Confirm that the whole trajectory to the brake command, not just initial motion, is available to both policies."""

from live import *


def collect():
    logs = []
    for seed in NEW:
        m = scene.build(seed)[0]
        start = settled(m)
        m.geom("terrain").priority[0] = 1
        for f in TEST_F:
            m.geom("terrain").friction[0] = f
            d = copy.copy(start)
            x = pose(d)
            axis = np.array([np.cos(x[2]), np.sin(x[2])])
            data = []
            for _ in range(20):
                step(m, d, (10, 0))
                data.append([float((pose(d)[:2] - x[:2]) @ axis), float((wheels(d) - wheels(start)).mean())])
            logs.append(data)
    a = np.concatenate([np.load("traction.npz")["tracks"][:, :, :2], np.array(logs)])
    np.testing.assert_allclose(a[:, :5], np.load("live.npz")["cases"][:, 5:10, :], atol=1e-10)
    np.savez_compressed("trigger.npz", positions=a)


if __name__ == "__main__":
    collect()
    score_live(True)
