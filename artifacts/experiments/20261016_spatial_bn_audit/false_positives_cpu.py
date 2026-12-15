"""Describe TEST errors of already fitted readers. No fitting or calibration.

Uses the FIT-selected lambdas and FIT-only rate thresholds recorded by the main
audit. Sleep/night groups are exact diagnostic labels used only for analysis.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json
from pathlib import Path
import torch

OUT=Path(__file__).resolve().parents[3]/'artifacts/eda/spatial_bn_audit_v1'


def main():
    torch.set_num_threads(1)
    saved=torch.load(OUT/'diagnostic_scores.pt',weights_only=False,map_location='cpu')
    calibration=json.loads((OUT/'calibration.json').read_text())
    result={'definition':'FIT-CV reader and FIT-derived rate threshold; TEST labels only characterize errors; no threshold/statistics selected on TEST','variants':{}}
    for name,scores in saved['scores'].items():
        row={}
        for i,label_name in enumerate(('zombie','cow')):
            probe=calibration['variants'][name]['ridge'][label_name]
            threshold=probe['test'][str(probe['cv_lambda'])]['threshold']
            predicted=scores[:,i]>threshold
            labels=saved['labels'][:,i]
            false_positive=predicted&~labels
            row[label_name]={'fp':int(false_positive.sum()),'tp':int((predicted&labels).sum()),'threshold':threshold,'groups':{}}
            for group,frames in saved['frame_masks'].items():
                mask=frames.repeat_interleave(63)
                negative=~labels&mask
                row[label_name]['groups'][group]={'negative_cells':int(negative.sum()),'fp':int((false_positive&mask).sum()),'fp_rate':float((false_positive&mask).sum()/negative.sum().clamp_min(1))}
        result['variants'][name]=row
    (OUT/'false_positives.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
