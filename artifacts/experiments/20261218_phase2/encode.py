"""Reproduce the published gaze loop across life boundaries. Reusable independent observations."""

from pathlib import Path
import time
import sys
import json
import torch
import numpy as np
from saccade import model as M, train as T, gaze_rollout as GR
from saccade.eval import ap1 as EV

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
CK = ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt"
DEV = torch.device("cuda")


def guard():
    if int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 6 * 1024**2:
        raise MemoryError("host pressure")


def init():
    torch.cuda.set_per_process_memory_fraction(0.69)
    ck = torch.load(CK, map_location="cpu", weights_only=False, mmap=True)
    m = M.M0(ck["cfg"]).eval().to(DEV)
    m.load_state_dict(ck["model"])
    m.requires_grad_(False)
    return m, ck


def addresses(mem):
    loc = mem.location
    k = loc.world.nonzero().flatten()
    # Table accelerates the fixed learned camera comparison. No geometry labels here.
    phases = loc.sightings(loc.phase(torch.zeros(1, 2, device=DEV)))[0]
    dx = torch.cartesian_prod(*[torch.arange(-63, 64, device=DEV)] * 2)
    rows = []
    val = []
    for block in dx.split(128):
        code = loc.sightings(loc.phase(block))
        score = (phases @ code.transpose(1, 2)) / loc.W.shape[0]
        a, b = score.max(-1)
        val.append(a.cpu())
        rows.append(torch.where(a.double() > mem.null, k[b], -1).cpu())
    valid = torch.cat(rows).view(127, 127, -1)
    assert torch.equal(valid[63, 63], k.cpu())
    np.savez(
        ROOT / "calibration.npz",
        dest=k.cpu().numpy(),
        src=valid.numpy().astype("i1"),
        score=torch.cat(val).numpy().reshape(127, 127, -1),
    )
    print("calibrated", len(k), int((valid >= 0).sum()), flush=True)


class Capture:
    def __init__(self, m):
        self.mem = m
        self.val = []
        self.strength = []

    def __call__(self, i, x):
        if i % 2 == 0:
            v = self.mem.value(i // 2, x[:, :, : M.NT], self.fix)
            with torch.autocast("cuda", enabled=False):
                self.strength.append(self.mem.weight(i // 2, v))
            self.val.append(v.view(len(x), 82, 16))
        return x


def project(m, p, g, v, fix, gen):
    b = len(p)
    cfg = m.cfg
    # The observation writer uses no incoming place memory, record, action or belief.
    # No target from another time enters it. Fixed context noise, stored once for all arms.
    h = Capture(m.denoiser.place)
    code = torch.full((b, 1), M.shortcut_code(7, 2, 8), dtype=torch.long, device=DEV)
    assert m.denoiser.k_max == 8 and cfg["edm"]["shortcut"]["context_signal"] == 7
    h.fix = fix[:, None]
    with T.autocast(DEV, cfg):
        noise = M.context_noise(tuple(u[:, None].float() for u in (p, g, v)), 7 / 8, gen)
        m.denoiser.step(
            noise,
            code,
            torch.full_like(code, -1),
            m.belief.memory(torch.zeros(b, 1, 256, device=DEV)),
            h.fix,
            m.denoiser.new_cache(),
            place=h,
            pos=torch.zeros_like(h.fix),
        )
    return torch.stack(h.val, 1).half(), torch.stack(h.strength, 1).squeeze(-1)


@torch.no_grad()
def batch(m, eye, g, smoke):
    tic = time.monotonic()
    meta = dict(np.load(RUN / f"meta{g}.npz"))
    L = 64 if smoke else int(meta["length"].max())
    rgb = np.load(RUN / f"rgb{g}.npy", mmap_mode="r")
    b = len(rgb)
    rng = EV.generator(DEV, 718311 + g)
    ctx = EV.generator(DEV, 718411 + g)
    uniform = torch.rand(b, L, dtype=torch.float64, device=DEV, generator=rng)

    def dl(k):
        return torch.tensor(meta[k][:, :L], device=DEV)

    reset, ok, reward, done, act, pos = [
        dl(k) for k in ["first", "valid", "reward", "done", "act", "position"]
    ]
    cmd = act.roll(1, 1).long().masked_fill(reset, -1)
    act = act.long()
    pos = pos.long()
    carry = m.belief.initial(b, DEV)
    pred = torch.zeros(b, 256, device=DEV)
    record = m.record.zero(b, DEV)
    den = m.denoiser
    outputs = {}

    def store(name, value, start):
        x = value.cpu().numpy()
        if name not in outputs:
            outputs[name] = np.lib.format.open_memmap(
                RUN / f"{'smoke' if smoke else g}_{name}.npy", "w+", x.dtype, (b, L, *x.shape[2:])
            )
        outputs[name][:, start : start + x.shape[1]] = x

    for i in range(0, L, 32):
        guard()
        sl = slice(i, min(i + 32, L))
        l0 = sl.stop - i
        frames = torch.tensor(np.asarray(rgb[:, sl]), device=DEV)
        with T.autocast(DEV, m.cfg):
            p, v = m.perception.periphery(frames)
            earlier, after = m.record.scan(m.record.input(p), reset[:, sl], record)
            record = after[:, -1].clone()
            xp, xv = M.context_noise((p.float(), v.float()), 0.875, rng)
            code = torch.full_like(cmd[:, sl], M.shortcut_code(7, 2, 8))
            base = GR.physical_base(den, xp, xv, earlier, code, cmd[:, sl])
            base = tuple(z.transpose(0, 1).contiguous().unsqueeze(2) for z in base)
        fx = []
        bps = []
        for u in range(l0):
            t = i + u
            bps.append((pred * (~reset[:, t, None])).clone().half())
            args = (
                frames[:, u].contiguous(),
                p[:, u : u + 1].contiguous(),
                v[:, u : u + 1].contiguous(),
                after[:, u : u + 1].contiguous(),
                pred,
                reset[:, t].contiguous(),
                ok[:, t].contiguous(),
                reward[:, t : t + 1].contiguous(),
                done[:, t : t + 1].contiguous(),
                act[:, t : t + 1].contiguous(),
                uniform[:, t].contiguous(),
                pos[:, t].contiguous(),
            )
            look, pr, pred, carry, features = eye.step(args, carry, tuple(z[u] for z in base))
            fx.append(eye.centres[look])
        fix = torch.stack(fx, 1)
        bp = torch.stack(bps, 1)
        assert not bp[reset[:, sl]].count_nonzero()
        assert not earlier[reset[:, sl]].count_nonzero()
        with T.autocast(DEV, m.cfg):
            sharp = m.perception.sharp(M.crop(frames, fix).flatten(0, 1)).view(b, l0, 9, 64)
        # Store basis for each of the four shared interfaces.
        vals = []
        strength = []
        for part in torch.arange(b * l0, device=DEV).split(128):
            h, w = project(m, *(u.flatten(0, 1)[part] for u in (p, sharp, v, fix)), ctx)
            vals.append(h)
            strength.append(w)
        save = dict(
            p=p.half(),
            g=sharp.half(),
            v=v.half(),
            fix=fix.byte(),
            bp=bp,
            val=torch.cat(vals).view(b, l0, 4, 82, 16),
            strength=torch.cat(strength).view(b, l0, 4),
        )
        for name, tensor in save.items():
            assert tensor.isfinite().all()
            store(name, tensor, i)
        if i % 1280 == 0:
            print(
                g,
                i,
                L,
                round(time.monotonic() - tic, 2),
                round(torch.cuda.max_memory_allocated() / 2**20),
                flush=True,
            )
        del earlier, after, base, frames, save
    for x in outputs.values():
        x.flush()
    print("encoded", g, L, round(time.monotonic() - tic, 2), flush=True)
    if not smoke:
        (RUN / f"enc{g}.json").write_text(json.dumps(dict(width=L, t=time.monotonic() - tic)))


@torch.no_grad()
def main():
    m, ck = init()
    addresses(m.denoiser.place)
    ev = EV.Evaluation(ck, RUN / "unused", True, DEV)
    assert ev.version == 3521
    eye = ev.rollout(m)
    for i in range(9):
        if "--smoke" in sys.argv:
            return batch(m, eye, 0, True)
        if (RUN / f"enc{i}.json").exists():
            continue
        while not (RUN / f"batch{i}.json").exists():
            time.sleep(3)
        batch(m, eye, i, False)


if __name__ == "__main__":
    main()
