from joint import *


def main():
    setup()
    lanes = [lane(28, 23)]
    m = NS(visual=Vision(2).to(dev), denoiser=NS(place=None))
    db = History([695])
    n = 1024
    db.append(
        dict(
            visual_key=torch.randn(1, n, N, 64, device=dev, dtype=torch.float16, requires_grad=True),
            sensory=torch.randn(1, n, N, 4, 16, device=dev, dtype=torch.float16, requires_grad=True),
            life=torch.zeros(1, n, device=dev),
        )
    )
    ts = np.arange(960, 1024)[None]
    rd = SpatialRun(m, db, lanes, ts, torch.zeros(1, 64, 2, device=dev))
    print("parts", len(rd.parts))
    i, j, idx, col, clock, ends = rd.parts[0]
    q = torch.randn(j, 64, device=dev, requires_grad=True, dtype=torch.bfloat16)
    miss = torch.randn(j, 4, device=dev, requires_grad=True, dtype=torch.bfloat16)

    def run():
        with T.autocast(dev, dict(p1=dict(precision="bf16_autocast"))):
            out = rd.part(q, miss, rd.key, rd.val[:, 0], idx, col, clock, ends)
        out.square().mean().backward()

    run()
    torch.cuda.synchronize()
    with torch.autograd.profiler.profile(use_device="cuda") as prof:
        run()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=16))


if __name__ == "__main__":
    main()
