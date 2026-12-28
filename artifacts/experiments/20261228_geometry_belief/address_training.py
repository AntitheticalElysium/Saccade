"""Does a gradient currently reach camera placement through candidate selection?"""

from pathlib import Path
import json
import torch
from terminal_final import final_snapshot
from terminal import SP, N
import projection


def check():
    assert torch.is_grad_enabled()
    net, cfg, _ = final_snapshot(10)
    pos = N.record(10, 0)["position"]
    length = 65
    book = net.denoiser.place.store(1, length, "cpu")
    book.life.fill_(1)
    book.world.fill_(1)
    book.t = length - 1
    old = SP.point(pos[:, :length])[:, :, book.slots]
    eye = SP.eye(pos[:, :length])
    query = pos[0, length - 1 : length].clone().requires_grad_(True)
    one = torch.ones(1, dtype=torch.long)
    change = torch.zeros(3, requires_grad=True)
    args = (one - 1, one * (length - 1), query, one, one, length - 1)

    def placement(delta):
        book.point = torch.cat([old[..., :3] + delta, old[..., 3:]], -1)
        book.eye = eye + delta
        assert book.point.requires_grad and book.eye.requires_grad
        answer = book.candidates(*args)
        assert answer[-1].numel() and not any(z.requires_grad for z in answer)
        return answer

    baseline = placement(change)
    candidate = projection.fast(type(book).candidates)
    # The CPU branch in this wrapper delegates to the reference method.
    assert all(torch.equal(x, y) for x, y in zip(baseline, candidate(book, *args)))
    # Prove that a continuous projection of the same reports is differentiable.
    uv, z = SP.project(SP.view(query)[:, None, None], book.point[..., :3])
    continuous = uv[(z > 1) & (uv > 0).all(-1) & (uv < 9).all(-1)].mean()
    a, b = torch.autograd.grad(continuous, (query, change))
    assert torch.isfinite(continuous) and a.norm() > 0 and b.norm() > 0

    def indices(q):
        src, _, spans, _ = q
        cell = torch.arange(len(spans)).repeat_interleave(spans[:, 1].long())
        return set(zip(src.tolist(), cell.tolist()))

    altered = placement(change + torch.tensor([0.25, 0.0, 0.0]))
    orig, new = indices(baseline), indices(altered)
    assert orig != new
    out = dict(
        checkpoint=10,
        train=[10, 0],
        step=64,
        handoff_gradients=[x.requires_grad for x in baseline],
        source_pairs=len(orig),
        after_shift=len(new),
        common=len(orig & new),
        shift_metres=0.25,
        continuous_camera_gradient_norm=a.norm().item(),
        continuous_placement_gradient_norm=b.norm().item(),
        fast_cpu_fallback=True,
        cuda=False,
    )
    print(out)
    (Path(__file__).parent / "address_training.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    check()
