"""Apply the existing observation corruption to the record before a real-target fit."""
import json
import sys

import numpy as np
import torch

from .record_exposure import OUT, R, collect, test, train


def report_rows():
    with np.load(OUT/"record_diffusion_rows.npz") as tape, np.load(OUT/"record_exposure_rows.npz") as replay:
        np.testing.assert_array_equal(tape["sites"],replay["sites"])
        native=tape["native"]
        previous=replay["native"]
        np.testing.assert_array_equal(native<=8,previous<=8)
        np.testing.assert_array_equal(np.isfinite(native),np.isfinite(previous))
        finite=np.isfinite(native)
        peak=float(np.abs(native[finite]-previous[finite]).max())
        rnd=np.random.default_rng(121692).integers(len(native),size=(4096,len(native)))
        report={}
        for name in ("native","clean","robust_raw","robust_noisy"):
            hits=tape[name]<=8
            difference=hits.astype(float)-(native<=8)
            report[name]=dict(hits=hits.mean(0).tolist(),delta=difference.mean(0).tolist(),
                              interval=np.quantile(difference[rnd].mean(1),[.025,.975],axis=0).T.tolist())
        for name in ("robust_raw","robust_noisy"):
            delta=(tape[name]<=8).astype(float)-(tape["clean"]<=8)
            report[name]["vs_clean"]=np.quantile(delta[rnd].mean(1),[.025,.975],axis=0).T.tolist()
    (OUT/"record_diffusion.json").write_text(json.dumps(dict(world=R.W.WORLD,native_distance_max_difference=peak,
                                                            report=report),indent=2)+"\n")
    print({k:(z["hits"][-1],z["interval"][-1]) for k,z in report.items()},flush=True)


def main():
    torch.set_num_threads(2)
    model,cfg=R.load()
    model.requires_grad_(False)
    native=model.denoiser
    bank=collect(model,cfg,diffuse_record=True)
    clean,_=train(model,cfg,bank,False,whole=True)
    robust,_=train(model,cfg,bank,True,whole=True)
    variants=dict(native=native,clean=clean,robust_raw=robust,robust_noisy=robust)
    test(model,cfg,variants,stem="record_diffusion",arms={"robust_noisy":"context_noisy"})
    report_rows()


if __name__=="__main__":
    if sys.argv[1:]==["report"]:
        report_rows()
    else:
        main()
