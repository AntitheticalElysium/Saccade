"""Correct a supplementary reader mask using saved futures; no resampling."""
import json
import numpy as np
import torch
from . import run as R

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    R.check_pins()
    model, cfg, reader = R.N.load('f3')
    bank = torch.load(R.HERE / 'bank.pt', weights_only=False)
    original = json.loads((R.HERE / 'native_results.json').read_text())
    keep = torch.as_tensor(R.N.S.KEEP, device=R.DEV)
    out = []
    def read(parts, cell):
        p, _, v = parts
        x = torch.cat([p[:, 0].float(), v[:, 0, None].float().expand(-1, 81, -1)], -1)
        pred = reader(x)['kind'].argmax(-1)
        return (pred[:, cell] == 1).cpu().tolist(), (pred[:, :63][:, keep] == 1).any(-1).cpu().tolist()
    for row, previous in zip(bank, original):
        latent = torch.load(R.HERE / 'latents' / f"{row['index']:03d}.pt", weights_only=True)
        generated, real = [], []
        for j, parts in enumerate(latent):
            local, any_valid = read(tuple(x.to(R.DEV) for x in parts), row['meta']['cell'])
            assert local == previous['native'][j]['zombie_local'], ('changed local reading', row['index'], j)
            generated.append(any_valid)
        for source in range(3):
            fix = torch.tensor([7, 1], device=R.DEV).expand(8, -1)
            with R.TR.autocast(R.DEV, cfg):
                p = model.perception(torch.as_tensor(row['future'][source], device=R.DEV), fix)
            local, any_valid = read(tuple(x[:, None] for x in p.parts()), row['meta']['cell'])
            assert local == previous['real_successor'][source]['zombie_local']
            real.append(any_valid)
        out.append({'index': row['index'], 'generated': generated, 'real': real})
    a = np.array([r['generated'] for r in out], float)
    b = np.array([r['real'] for r in out], float)
    R.write('READER_SCOPE_AUDIT.json', {'cause': 'Raw zombie_any included player cell31, excluded by S1 KEEP during reader training.',
        'valid_map_cells': int(keep.sum()), 'all_local_decisions_unchanged': True,
        'generated_any_valid_mean': dict(zip(R.NAMES, a.mean((0, 2)).tolist())),
        'real_any_valid_mean': dict(zip(['empty', 'zombie', 'cow'], b.mean((0, 2)).tolist())),
        'no_resampling_or_refitting': True, 'rows': out,
        'script_sha256': R.sha(__file__), 'main_pins_sha256': R.sha(R.HERE / 'PINS.json')})

if __name__ == '__main__':
    main()
