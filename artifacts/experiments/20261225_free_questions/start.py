"""Before any training: how much of a question's attention falls on the thing asked for, when the parts of an experience are mixed before they are compared
(the motor `experience`) and when like is compared with like (`parts`).    CUDA_VISIBLE_DEVICES= python start.py      # -> start.txt"""
import torch
import torch.nn.functional as F

import motor as Q

Q.DEV = "cpu"
torch.set_num_threads(4)
z0 = torch.load(Q.OUT / "patches.pt", mmap=True)


class Z(Q.Mazes):
    def __init__(self, idx):
        for k, v in z0.items():
            setattr(self, k, v[idx].clone())
        self.mean, self.std = (torch.load(Q.OUT / "scale.pt")[k].cpu() for k in ("mean", "std"))


z, m, tot = Z(slice(960, 1000)), torch.arange(40), {}


def add(k, w, on, g, ok):
    hit = on == g[:, None] + 1
    tot.setdefault(k, []).append((w * hit).sum(1)[(hit & ok).sum(1) >= 8])


for t0 in (400, 700, 950):
    t = torch.full((40,), t0)
    for thing in range(0, 6, 2):
        g = torch.full((40,), thing)
        what, where, ok, (f, c) = z.entries(m, t, (t0 // 4 + 1) * 81, every=True)
        on = z.on[m[:, None], f, c].long()
        look = F.normalize((z.picture[m, g] - z.mean) / z.std, dim=-1) * 4
        add("every patch equally", ok.float() / ok.sum(1, keepdim=True), on, g, ok)
        cos = (what * look[:, None]).sum(-1) / 16
        for gain in (4, 16, 64):
            add(f"like with like, gain {gain}", (cos * gain).masked_fill(~ok, -1e9).softmax(1), on, g, ok)
        for seed in range(3):
            torch.manual_seed(seed)
            net = Q.Motor("experience")
            with torch.no_grad():
                k = net.heads(net.key(net.norm[-1](net.what(what) + net.where(Q.waves(where)))))
                goal = net.what(look)[:, None]
                for form, h in (("mixed, the goal alone", goal), ("mixed, as built", net.start + goal + net.present(torch.randn(40, 81 * 17 + 9)).unflatten(-1, net.start.shape))):
                    w = (net.heads(net.ask[0](net.norm[0](h))) @ k.transpose(-1, -2) / 32 ** .5).masked_fill(~ok[:, None, None], -1e9).softmax(-1)
                    for q in w.flatten(1, 2).unbind(1):
                        add(form, q, on, g, ok)
for k, v in tot.items():
    print(f"{k:28s} {100 * torch.cat(v).mean():.2f}% of the attention on the thing asked for")
