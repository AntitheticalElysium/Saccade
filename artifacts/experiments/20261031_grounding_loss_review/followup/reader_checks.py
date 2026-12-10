"""Counter support instrument power checks independent of any generated outputs."""
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from saccade.eval import s1 as S

HERE=Path(__file__).resolve().parent
CH=importlib.import_module('artifacts.experiments.20261030_decoder_diagnosis.checks')


def main():
    torch.set_num_threads(2);L=dict(np.load(S.LABELS/'s0_dev_labels.npz'));tpl=CH.templates(L);out={}
    gen=torch.Generator().manual_seed(610370)
    for cell,(vals,tt) in tpl.items():
        pair=torch.cdist(tt,tt);pair.fill_diagonal_(float('inf'));radius=.5*pair.min(1).values
        n=len(tt)
        exact=torch.cdist(tt,tt);known=(exact+1e-3 < radius[None]).any(1)
        ij=torch.nonzero(pair==pair.min())[0];mid=(tt[ij[0]]+tt[ij[1]])/2
        d=torch.cdist(mid[None],tt)[0];mid_known=bool((d+1e-3<radius).any())
        gray=torch.full_like(tt,127.5);gray_known=(torch.cdist(gray,tt)+1e-3<radius[None]).any(1)
        noise=torch.rand((100,tt.shape[1]),generator=gen)*255
        noise_known=(torch.cdist(noise,tt)+1e-3<radius[None]).any(1)
        assert known.all() and not mid_known and not noise_known.any()
        out[str(cell)]={'exact_correct_and_supported':int(known.sum()),'templates':n,'closest_pair_midpoint_supported':mid_known,
                        'uniform_gray_supported':int(gray_known.sum()),'random_images_supported':int(noise_known.sum()),
                        'random_images':100,'min_separation_u8_l2':float(pair.min())}
    (HERE/'reader_checks.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
