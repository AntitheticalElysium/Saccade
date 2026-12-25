"""Causal dissection of the learned motion query, given real current AP1 states.
Ground-truth destination is used ONLY here, to test the learned readout."""

from .common import torch, np, dump, save, measure, log, guard, archive
from .fit import rebuild
from .dataset import read
from .evaluate import rawcode
import torch.nn.functional as F
import sys


@torch.no_grad()
def weights(net, x, cmd):
    layer = net.read
    k = F.layer_norm(x, (layer.width,))
    q = net.key(net.command(cmd))
    keys = layer.query(q).view(len(x), layer.heads, layer.width)
    bias = layer.position(q).view(len(x), layer.heads, -1)
    return (torch.bmm(keys, k.transpose(1, 2)) * layer.width**-0.5 + bias).softmax(2)


@torch.no_grad()
def main(seed):
    guard()
    net = rebuild("motion", "world", seed)
    d = read("dev")
    a = archive("audit_world_16201")
    ep = d["episode"].numpy()
    y = a["labels"]
    assert np.array_equal(a["ep"], ep[::128])
    stay = np.where((rawcode() == 0).all(1))[0].item()
    offsets = [30, 32, 22, 40]
    entries = []
    for act, src in enumerate(offsets):
        other = offsets[act ^ 1]
        chunks = []
        for ii in torch.arange(len(ep)).split(128):
            x = d["world"][ii].float()
            cmd = torch.full_like(ii, 1 + act)
            alpha = weights(net, x, cmd)
            hits = []
            # Unrelated parallel pair in the same view; same distance, same operation.
            j = 9 if act < 2 else 1
            for ij in [None, [src, other], [src + j, other + j], [src - j, other - j]]:
                w = x.clone()
                if ij is not None:
                    w[:, ij] = x[:, ij[::-1]]
                hits.append(net(dict(second=w), cmd).argmax(1))
            chunks.append((torch.stack(hits, 1), alpha[:, :, src], alpha.argmax(2), alpha.mean(0)))
        entries.append(
            [torch.cat(k) if i < 3 else torch.stack(k).mean(0) for i, k in enumerate(zip(*chunks))]
        )
    z, t, m, w = (torch.stack(a, 1).numpy() for a in zip(*entries))
    base = z[:, :, 0]
    flipped = np.stack([y[:, j ^ 1] for j in range(4)], 1)
    mask = (y == stay) != (flipped == stay)
    change = z != base[:, :, None]
    result = dict(
        rows=len(ep),
        direct=measure(ep, base == y),
        destination=measure(ep, change[:, :, 1], mask),
        adjacent=measure(ep, change[:, :, 2:].mean(2), mask),
        same=measure(ep, change[:, :, 1], ~mask),
        avg_target=t.mean(0),
        argmax_target=(m == np.array(offsets)[None, :, None]).mean(0),
        top_tokens=w.argmax(-1).T,
        destination_per_direction=[measure(ep, change[:, i, 1], mask[:, i]) for i in range(4)],
    )
    save(f"localization_{seed}", actions=z, weight=w, mass=t, valid=mask, episode=ep)
    dump(f"localization_{seed}", result)
    log(result["destination"], result["adjacent"], result["argmax_target"], result["top_tokens"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
