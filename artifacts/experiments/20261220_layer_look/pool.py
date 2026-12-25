"""Change just where the one-way state acts. Use the look token itself as the pooling query."""

import fit
from tokens import Eye
from tape import torch, SEEDS
import math, gc


class Pool(Eye):
    def finish(self, x, code):
        h = self.base.stem(x)
        query = self.base.query[None].expand(len(h), -1)
        if code is not None:
            query = query + self.out(code)
        weights = ((h * query[:, None]).sum(-1) / math.sqrt(48)).softmax(-1)
        scene = (weights[..., None] * h).sum(-2)
        return self.base.head(torch.cat([h, scene[:, None].expand_as(h)], -1))

    def forward(self, x, kv=None, plan=None, mode=None):
        mode = mode or self.mode
        if mode == "plain":
            return self.base(x)
        return self.finish(x, self.token(kv, "last" if mode == "pool_last" else mode))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    fit.Eye = Pool
    for seed in SEEDS:
        for arm in ["pool", "pool_last"]:
            fit.fit(arm, seed)
            gc.collect()
