"""Measure the first projection's response to an isolated record write."""
import json
from pathlib import Path

import torch

from saccade import train as TR
from saccade.model import Record

OUT=Path(__file__).resolve().parent/"run"


def main():
    torch.set_num_threads(2)
    runs={"craftax":"20261116_p15","pacman":"20261204_ap1_pacman_v2"}
    report={}
    age=torch.arange(1,129)
    for k,run in runs.items():
        leaf="run/world/ckpt_10.pt" if k=="pacman" else "run/ckpt_10.pt"
        ck=torch.load(TR.ROOT/"artifacts/experiments"/run/leaf,map_location="cpu",weights_only=False)
        record=Record(ck["cfg"])
        width=record.channels*len(record.a)
        first=ck["model"]["denoiser.record_read.0.weight"][:,:2*width].float()
        weights=first.reshape(len(first),2,record.channels,-1)
        write=record.a.pow(age[:,None]-1)*record.b
        matrix=torch.einsum("ocm,tm->toc",weights[:,0],write.real)
        matrix+=torch.einsum("ocm,tm->toc",weights[:,1],write.imag)
        norm=matrix.square().sum((1,2)).sqrt()
        report[k]=dict(age=age.tolist(),frobenius=norm.tolist(),recent_to_later=float(norm[:4].mean()/norm[4:32].mean()))
    (OUT/"record_projection_eda.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:{"ages_1_4_over_5_32":v["recent_to_later"],"selected":[round(v["frobenius"][i-1],4) for i in (1,4,8,16,32,64)]}
           for k,v in report.items()})


if __name__=="__main__":
    main()
