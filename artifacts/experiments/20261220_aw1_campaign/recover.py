"""Only the failed pilot. Recreate its original input precision on restart and test the identical second chunk."""

import json, torch
from adapt import Continuation, Active, setup, ROOT, DEV
from net import np

if __name__ == "__main__":
    setup()
    tag = "pilot_direct"
    a = Continuation(tag, [], base=ROOT.parents[1] / "saccade_ap1/p1_world1/ckpt_10.pt")
    a.eye = Active(a, "direct")
    stream = a.eye.exec
    before = list(stream.state)
    before[2] = before[2].bfloat16()
    stream.state = tuple(before)
    ref = json.loads((ROOT / f"{tag}_repeat.json").read_text())
    z = a.run_update(64, 256, 4, True)
    delta = float(np.any(np.asarray(ref["fix"]) != np.asarray(z["fix"]), axis=2).mean())
    out = dict(look_delta=delta, g1_delta=z["g1"] - ref["g1"], earlier_failed_delta=0.02734375)
    print(out, flush=True)
    (ROOT / "old_precision.json").write_text(json.dumps(out, indent=2) + "\n")
