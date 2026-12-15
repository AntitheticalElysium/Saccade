"""Pack sufficient episode statistics and a standalone verifier with the two-page brief."""
from io import BytesIO
from pathlib import Path
import zipfile
import numpy as np
from .train_arm import HERE,OUT


def episode_sums(file,cohort):
    with np.load(file) as z:
        mask='changed' if cohort=='changes' else 'archive'
        include=np.ones(len(z['episode']),bool) if mask=='changed' else z['regular']
        err=.10*z[f'intact0_rgb_{mask}']+.55*z[f'intact4_rgb_{mask}']
        return np.bincount(z['episode'],weights=np.where(include,err,0.))


def main():
    columns={}
    for seed in (73034,94673):
        for case in ('ordinary','load','replicate','changes','replicate_drift'):
            for baseline in ('ridge','balanced_min'):
                def data(m):return episode_sums(OUT/f'eval/{m}_{seed}_{case}.npz',case)
                columns[f'pixel_{case}_{seed}_vs_{baseline}']=np.stack([data('mub_min'),data(baseline)],1)
        for policy in ('own','fixed'):
            def dreams(m):
                with np.load(OUT/f'dreams/{m}_{seed}.npz') as z:
                    return np.stack([z[f'{policy}_{d}_rgb'].astype(float) for d in range(4)]).mean((0,2))
            columns[f'dream_{policy}_{seed}_vs_ridge']=np.stack([dreams('mub_min'),dreams('ridge')],1)
    for panel in ('replicate','untouched'):
        columns[f'pixel_{panel}_second_frozen_world_vs_ridge']=np.stack([
            episode_sums(OUT/f'eval/{mode}_2_{panel}.npz',panel) for mode in ('mub_min','ridge')],1)
    with np.load(OUT/'interference.npz') as i,np.load(OUT/'native_damage.npz') as r:
        for col,label in [(3,'raw_peak'),(4,'raw_rms'),(6,'injected_peak'),(7,'injected_rms')]:
            def sums(m):return [sum(i[f'{m}_stress_{e}_{s}'][:,col].sum() for s in range(4)) for e in range(12)]
            columns['write_random_'+label]=np.stack([sums('mub'),sums('balanced')],1)
            if col>=6:
                native=[sum(r[f'stress_{e}_{s}'][:,col-4].sum() for s in range(4)) for e in range(12)]
                columns['write_native_'+label]=np.stack([sums('mub'),native],1)
    with np.load(OUT/'retained.npz') as retained:
        for baseline in ('ridge','balanced'):
            def sums(m):return [sum(retained[f'{m}_stress_{e}_{s}'][:,0].sum() for s in range(4)) for e in range(12)]
            columns['write_loss_peak_vs_'+baseline]=np.stack([sums('mub'),sums(baseline)],1)
    buf=BytesIO();np.savez_compressed(buf,**columns)
    out=HERE/'output'
    readme='''Saccade / Continuous place memory\n\nRead the enclosed two-page case study. To reproduce its paired percentages and 95% intervals, unpack these files together and run python verify_brief.py with NumPy installed. No GPU or world checkpoint is required. Each dataset row is one episode, each column one arm. They contain error or disturbance sums for the pixel and write comparisons, and draw-averaged per-root errors for dreams. Repeated requests, stores and stochastic draws remain together in the bootstrap. Negative values indicate lower error or lower disturbance.\n\nThe candidate is the online minimum-correction writer with Guo et al.'s 256-dimensional real mutually unbiased bases (https://arxiv.org/pdf/2612.03155v1). The balanced control uses a random orthogonal basis constrained to preserve the shared direction. “Replicate” denotes the high-load monitor panel that informed the refinement. “Load” denotes the independent high-load DEV cohort. Both training seeds share a pretrained world.\n'''
    with zipfile.ZipFile(out/'Saccade_empirical_replay.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(out/'pdf/Saccade_place_memory.pdf','Saccade_place_memory.pdf')
        z.write(HERE/'verify_brief.py','verify_brief.py')
        z.writestr('episode_sums.npz',buf.getvalue())
        z.writestr('README.txt',readme)
if __name__=='__main__':main()
