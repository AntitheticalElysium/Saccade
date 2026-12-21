"""Measure the original release workload with live optimized gaze operators.
No promotion in the actual training tree. These remain deliberately store-free diagnostic windows."""

from common import *
import optimize, tempfile
from saccade import data as data, predictive_eye as eye


def run():
    start()
    optimize.install("scan+eye+nofill+norm+inject+mirror+all")
    raw = torch.load(encode.CK, map_location="cpu", weights_only=False, mmap=True)
    cfg = raw["cfg"]
    m = M.M0(cfg).to(dev)
    m.load_state_dict(raw["model"])
    m.eval()
    score = data.load_split(cfg)["monitor"]
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        ctrl = eye.Controller(m, cfg, Path(folder), dev, 1)
        ctrl.load_state(dict(raw["fixation_controller"], trace_rows=0, log_bytes=0))
        print("Ready", len(score), ctrl.served_version, ctrl.version, flush=True)
        torch.cuda.synchronize()
        t = time.monotonic()
        with torch.no_grad():
            ctrl.release(m, score, 25600000)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - t
        result = json.loads(ctrl.log.read_text().strip().splitlines()[-1])
    original = json.loads((encode.CK.parent / "predictive_gaze.jsonl").read_text().splitlines()[-1])
    save("release", dict(seconds=elapsed, prior=original, now=result))
    print("elapsed", elapsed)


if __name__ == "__main__":
    run()
