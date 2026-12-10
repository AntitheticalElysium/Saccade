"""Exact metadata-only terminal exposure under the different window samplers.

No encoder/model calls, training, simulator or image reads. Terminal events are
not equated with zombie attacks. JointSampler numbers are expectations; legacy
pool/ledger rates use saved alive flags, including natural terminal main rows.
"""
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/eda/encoder_recipe_audit_v1/terminal_exposure.json'


def load(path):
    return torch.load(ROOT / path, map_location='cpu', weights_only=False, mmap=True)


def main():
    torch.set_num_threads(2)
    dataset = ROOT / 'artifacts/lewm_m4_canonical/raw/dataset.json'
    episodes = json.loads(dataset.read_text())['contract']['audit']['episodes']
    eligible = [e for e in episodes if e['split'] == 'train' and e['uniform'] and e['steps'] >= 3]
    windows = sum(e['steps'] - 2 for e in eligible)
    # Recorded episode contracts count at most one terminal; no reset occurs
    # inside an episode. Exactly one length4 window includes a terminal at end.
    assert all(e['terminals'] in (0, 1) for e in eligible)
    terminals = sum(e['terminals'] for e in eligible)
    joint = dict(eligible_windows=windows, terminal_ending_windows=terminals,
                 probability_per_window=terminals / windows,
                 expected_terminal_targets_in_1280000_draws=1280000 * terminals / windows,
                 probability_per_patch_target_position=(terminals / windows) / 2,
                 probability_per_cls_target_position=(terminals / windows) / 3)
    short = load('artifacts/eda/spatial_pool_v1/pool.pt')
    main_rows = (~short['terminal']).nonzero()[:, 0]
    held = main_rows[torch.randperm(len(main_rows), generator=torch.Generator().manual_seed(1))[:2048]]
    rows = torch.cat([main_rows[~torch.isin(main_rows, held)], short['terminal'].nonzero()[:, 0]])
    deaths = ((~short['alive'][rows, 1:]) & short['alive'][rows, :-1]).sum(1)
    d6 = dict(training_rows=len(rows), terminal_branch_rows=int(short['terminal'][rows].sum()),
              actual_terminal_rows=int((deaths > 0).sum()),
              probability_per_window=float(deaths.double().mean()),
              probability_per_target_position=float(deaths.double().mean()) / 5)
    long = load('artifacts/eda/levers_mamba_long_pools_v1/raw/labels.pt')
    alive = long['alive'].bool()
    death = (~alive[:, 1:]) & alive[:, :-1]
    # Loss for a start t spans native transitions t..t+14 inclusive.
    event_by_start = torch.stack([death[:, start:start + 15].sum(1) for start in range(49)], 1)
    pterm = 8071 / (24576 - 2048 + 8071)
    main, term = ~long['terminal'], long['terminal']
    pmain_event = float(event_by_start[main].double().mean())
    pterm_event = float(event_by_start[term, 48].double().mean())
    p = (1 - pterm) * pmain_event + pterm * pterm_event
    d16 = dict(terminal_branch_probability=pterm, actual_terminal_probability_main_branch=pmain_event,
               actual_terminal_probability_terminal_branch=pterm_event,
               actual_terminal_probability_per_window=p, probability_per_target_position=p / 15)
    ledger_path = ROOT / 'artifacts/eda/oracle_v1/direct_generator/data/windows.pt'
    ledger = torch.load(ledger_path, map_location='cpu', weights_only=False)
    events = event_by_start[ledger[:, 0], ledger[:, 1]]
    icpi = dict(eligible_windows=len(ledger), terminal_row_metadata_windows=int(term[ledger[:, 0]].sum()),
                actual_terminal_windows=int((events > 0).sum()),
                probability_per_window=float(events.double().mean()),
                probability_per_target_position=float(events.double().mean()) / 15,
                expected_terminal_targets_in_48000_draws=float(events.double().mean()) * 48000)
    result = {'cpu_only': True, 'images_or_model_calls': 0, 'joint_uniform_4frame': joint,
              'D6_uniform_curated_rows': d6, 'D16_terminal_mixture': d16,
              'IC_PI_bright_L16_ledger': icpi,
              'limits': ['Rates compare terminal outcomes, not zombie attacks or health-drop mechanisms.',
                         'Expectations are not actual sampled counts or independent events.',
                         'D_control has an additional replay-valid row restriction; the D16 rate here is the preceding unrestricted long sampler.'],
              'inputs_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in (Path(__file__), dataset, ledger_path)}}
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
