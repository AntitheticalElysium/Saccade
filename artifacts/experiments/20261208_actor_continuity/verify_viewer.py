"""Verify the complete display pipeline against the isolated audit, without drawing assets."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from .tapes import VIEW, PLAY, OUT, READER, SUP


class NumericSink:
    def draw(self, state):
        return state


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    tape=np.load(OUT/"tape0.npz")
    reader=PLAY.load_reader(READER)
    display=VIEW.display_class("latent",SUP/"phase-reader.pt",True,False)(
        reader,NumericSink(),1,supplement=PLAY.Supplement(reader,SUP/"hidden-reader.pt"),tracks=PLAY.ActorTracks())
    expected=np.load(OUT/"screen-0.npz")
    world=SimpleNamespace(score=0,initial_tokens=torch.tensor(tape["initial"]).reshape(81,16))
    display.reset(world)
    positions=[]
    for i,(p,h,r) in enumerate(zip(tape["p"],tape["h"],tape["reward"],strict=True)):
        display.render(torch.tensor(p),float(r),torch.tensor(h),False)
        frame=display.frame
        assert frame["phase"]==expected["supported_phase"][i+1]
        points=[frame["pac"],*frame["ghosts"]]
        positions.append([(q[0]+32,q[1]) if q is not None else (np.nan,np.nan) for q in points])
    # The state passed to drawing uses whole pixels; a death can reuse the last pose.
    x=np.asarray(positions)
    y=expected["supported"][1:]
    both=np.isfinite(x[...,0])&np.isfinite(y[...,0])
    mismatch=np.isfinite(x[...,0])!=np.isfinite(y[...,0])
    active=expected["supported_phase"][1:]==0
    report=dict(frames=len(x),phase_equal=True,active_visibility_mismatches=int(mismatch[active].sum()),
                max_coordinate_rounding=float(abs(x-y)[both].max()))
    print(report,flush=True)
    assert report["active_visibility_mismatches"]==0 and report["max_coordinate_rounding"]<=1.01
    (OUT/"viewer.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
