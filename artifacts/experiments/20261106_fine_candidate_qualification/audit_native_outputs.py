"""Post-result descriptive re-read of SAVED latents; no new forecast or fitting."""
import json
from pathlib import Path
import numpy as np
import torch
from saccade.eval import s1 as S

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    rows = json.loads((HERE/'native_results.json').read_text())
    bank = torch.load(HERE/'native_sources.pt', map_location='cpu', weights_only=False)
    pins = json.loads((HERE/'PINS.json').read_text())['models']
    output = []
    for world in ('f2', 'f3'):
        reader = S.load_reader(ROOT/pins[world]['reader'], ROOT/pins[world]['checkpoint'], 'cpu')
        for row in rows:
            if row['world'] != world or row['role'] != 'primary':
                continue
            meta = next(b for b in bank if b['index'] == row['index'])
            cells = np.flatnonzero(meta['region'])
            readings, latents = [], []
            for condition in row['draws']:
                parts = torch.load(ROOT/condition['latent_artifact'], map_location='cpu', weights_only=False)
                p, v = parts[0][:, 0, :63].float(), parts[2][:, 0].float()
                cls = reader(torch.cat([p, v[:, None].expand(-1, 63, -1)], -1))['kind'].argmax(-1).numpy()
                event = (cls[:, cells] == meta['meta']['ky']).any(-1)
                readings.append({'condition': condition['condition'], 'same_kind_in_region': float(event.mean()),
                    'same_kind_anywhere': float((cls == meta['meta']['ky']).any(-1).mean()),
                    'any_mob_in_region': float((cls[:, cells] > 0).any(-1).mean()),
                    'mean_map_mob_count': float((cls > 0).sum(-1).mean()),
                    'cpu_vs_original_event_disagreements': int((event != np.array(condition['events'])).sum())})
                latents.append(parts[0].float())
            raw = {}
            for name, a, b in [('present_fine_effect', 0, 4), ('removed_fine_effect', 1, 5)]:
                d = latents[a] - latents[b]
                spread = (latents[a] - latents[a].mean(0)).square().mean().sqrt()
                raw[name] = {'future_periphery_rms_delta': float(d.square().mean().sqrt()),
                    'within_condition_sample_rms': float(spread),
                    'delta_over_sample_spread': float(d.square().mean().sqrt()/spread),
                    'identical_draws': int((d.flatten(1).abs().max(-1).values == 0).sum())}
            output.append({'world': world, 'index': row['index'], 'render_index': row['render_index'],
                           'readings': readings, 'raw_future': raw})
    (HERE/'native_output_audit.json').write_text(json.dumps(output, indent=2)+'\n')


if __name__ == '__main__':
    main()
