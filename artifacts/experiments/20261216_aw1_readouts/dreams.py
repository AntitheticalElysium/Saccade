"""Full-life stream up to the branch. Only one sampled displacement drives RoPE and the archive.
No ground sensors or target frames after the cut enter any model state.
"""

from .common import np, torch
from .fit import MOTION, SEEDS, location


def choice():
    scores = {}
    for name in MOTION:
        scores[name] = np.mean(
            [
                min(
                    v[2]
                    for v in torch.load(location("motion", name, j), weights_only=True, map_location="cpu")[
                        "epochs"
                    ]
                )
                for j in SEEDS[:2]
            ]
        )
    preferred = min(scores, key=scores.get)
    integrated = min(["joint", "world", "fusion"], key=scores.get)
    names = list(dict.fromkeys(["historical", "perception", preferred, integrated, "world"]))
    return names, scores


class Driver:
    def __init__(self, code):
        self.code = code

    def sample(self, p, v, a, u):
        ix = (u[:, None] > self.lp.exp().double().cumsum(1)).sum(1).clamp_max(len(self.code) - 1)
        return self.code[ix].long(), self.lp

    def index(self, delta):
        return (delta[:, None] == self.code).all(2).long().argmax(1)


def forecasts(st, cmd, heads, h, order):
    inp = dict(b=st.b, post=st.pred[:, 0], p=st.p, v=st.v, world=st.world)
    out = {"historical": h(st.p, st.v, cmd)[:, order]}
    for name, net in heads.items():
        out[name] = net(net.inputs(inp, torch.arange(len(cmd))), cmd).log_softmax(1)
    return out
