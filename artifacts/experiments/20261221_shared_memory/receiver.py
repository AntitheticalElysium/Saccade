from study import torch, nn, sys, setup
import study as S
import bridge


class Only(nn.Module):
    def __init__(self, mlp, linear):
        super().__init__()
        self.linear = linear
        if linear:
            self.mapper = nn.Linear(256, 256)
            nn.init.zeros_(self.mapper.weight)
            nn.init.zeros_(self.mapper.bias)
        else:
            self.mapper = mlp

    def forward(self, x):
        if self.linear:
            return self.mapper(x[:, :, 256:])
        return self.mapper(torch.cat([torch.zeros_like(x[:, :, :256]), x[:, :, 256:]], 2))


def build(tag):
    net = S.Read(tag)
    if "linear" in net.parts or "nostate" in net.parts:
        net.read = Only(net.read, "linear" in net.parts)
    return net


S.getnet = build
if __name__ == "__main__":
    setup()
    bridge.fits(sys.argv[1:])
