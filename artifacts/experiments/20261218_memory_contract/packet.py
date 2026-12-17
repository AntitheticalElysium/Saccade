"""Can an immutable packet reproduce AP1 sensory features without storing a whole RGB frame?"""

from importlib import import_module
from pathlib import Path
import json
import torch
import torch.nn.functional as F
import numpy as np

C = import_module("artifacts.experiments.20261217_phase1_evidence.common")
R = import_module("artifacts.experiments.20261217_phase1_evidence.capture")
M = C.M
ROOT = Path(__file__).parent


def restore(peripheral_u8, sharp_u8, light, v):
    n = len(peripheral_u8)
    lighting = M.out_map(v.light(light), v.s)
    h = peripheral_u8.float().view(n, M.N, -1) / 127.5 - 1
    for linear, film in zip(v.p_layers, v.film):
        a, b = film(lighting).unsqueeze(1).chunk(2, -1)
        h = F.gelu(linear(h)) * (1 + a) + b
    return M.out_map(v.p_out(h), v.s), v.sharp(sharp_u8), lighting


def unpack(frame, fix, acuity):
    batch = len(frame)
    a = frame.view(batch, 9, 7, 9, 7, 3).permute(0, 1, 3, 5, 2, 4).reshape(-1, 3, 7, 7).float()
    coarse = F.adaptive_avg_pool2d(a, acuity).round().to(torch.uint8).reshape(batch, 81, 3, acuity, acuity)
    crop = M.crop(frame, fix)
    rgb = frame.float() / 255
    light = torch.cat([rgb.mean((1, 2)), rgb.std((1, 2))], 1)
    return coarse, crop, light


def run():
    ck = torch.load(C.CK, map_location="cpu", weights_only=False, mmap=True)
    v = M.Perception(ck["cfg"])
    v.load_state_dict(
        {k[len("perception.") :]: a for k, a in ck["model"].items() if k.startswith("perception.")}
    )
    v.eval()
    eps = C.S.episodes(C.cohort())
    batch = []
    gaze = []
    for path in sorted(C.RUN.glob("site_*.pt")):
        q = R.restore(path)
        t, e = q["t"], q["e"]
        batch.append(C.D.frames_of(eps[e], t, t)[0])
        gaze.append(R.restore(C.RUN / f"encoded_{e:04d}.pt")["fix"][t])
    x = torch.tensor(np.stack(batch))
    fix = torch.stack(gaze)
    assert len(x) == 436

    def gradient(tup):
        return torch.autograd.grad(sum(t.square().mean() for t in tup), list(v.parameters()))

    def size(t):
        return t[0].numel() * t.element_size()

    n = 0
    diff = 0.0
    seen = set()
    # Independently vary the crop on one scene to cover centers absent from the historical tape.
    locations = torch.cartesian_prod(torch.arange(1, 8), torch.arange(1, 8))
    for images, windows in [(x, fix), (x[:1].repeat(49, 1, 1, 1), locations)]:
        for b, poses in zip(images.split(16), windows.split(16)):
            pkt = unpack(b, poses, v.acuity)
            f = v(b, poses).parts()
            rec = restore(*pkt, v)
            for orig, h in zip(f, rec):
                torch.testing.assert_close(orig, h, rtol=0, atol=0)
            diff = max(diff, max((a - z).abs().max().item() for a, z in zip(gradient(f), gradient(rec))))
            seen.update(map(tuple, poses.tolist()))
            n += len(b)
    assert diff == 0 and len(seen) == 49 and n == 485
    bytes_per = list(map(size, pkt))
    z = dict(
        n=len(x),
        extra_fixations=49,
        distinct_windows=len(torch.unique(fix, dim=0)),
        max_difference=0,
        grad_difference_all_batches=diff,
        inputs=bytes_per,
        packet_bytes=sum(bytes_per),
        tokens_fp16=sum(t[0].numel() * 2 for t in f),
        full_pixels=size(b),
        projected_fp16=4 * 82 * 16 * 2,
        denoiser_fp16=4 * M.NT * ck["cfg"]["denoiser"]["width"] * 2,
    )
    print(z)
    (ROOT / "packet.json").write_text(json.dumps(z, indent=2) + "\n")


if __name__ == "__main__":
    run()
