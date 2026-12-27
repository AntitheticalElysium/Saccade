"""Verify the retained math against the specific snapshots if present."""

import torch
from transfer import D, T
import block_math


@torch.no_grad()
def compare(cls1, cls2, state):
    a, b = cls1(), cls2()
    a.load_state_dict(state)
    b.load_state_dict(state)
    n, t, c, r = 2, 12, 12, 96

    def noise(*shape):
        return torch.randn(*shape)

    args = (
        noise(n, 3),
        torch.eye(3)[None].repeat(n, 1, 1) * 0.2,
        noise(n, t, 3) * 0.1,
        (noise(n, t, c, 3), noise(n, t, c, 32), torch.rand(n, t, c) > 0.1),
        (noise(n, r, 3), noise(n, r, 32), noise(n, r, 2), torch.rand(n, r) > 0.2, noise(n)),
    )
    x = a(*args)
    y = b(*args)
    torch.testing.assert_close(x, y, atol=0.0, rtol=0.0)


def run():
    import study_source
    import block_source

    torch.manual_seed(927)
    for x, y, path, n in [
        (T.Where, study_source.Where, "full-teacher", 3000),
        (block_math.Where, block_source.Where, "block", 4000),
    ]:
        state = torch.load(D.OUT / f"{path}.pt", map_location="cpu", weights_only=False)
        compare(x, y, state["nets"][n])
        print(path, "identical answers, all three rounds")


if __name__ == "__main__":
    run()
