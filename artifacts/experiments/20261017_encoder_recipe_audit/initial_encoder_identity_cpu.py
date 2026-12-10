"""Construct the new recipe's initial encoder on CPU; no forward or training."""
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from d4mj.config import load_recipe
from d4mj.lewm import LeWMEncoder
from d4mj.sources import tensor_state_digest


def main():
    torch.set_num_threads(2)
    recorded = json.loads((ROOT / 'artifacts/eda/encoder_recipe_audit_v1/original_joint_lineage_cpu.json').read_text())
    config = load_recipe(ROOT / 'd4mj/recipes/lewm_mamba_raw.json')
    torch.manual_seed(config.seed)
    encoder = LeWMEncoder(config).cpu()
    current = tensor_state_digest(encoder.state_dict())
    expected = recorded['canonical']['raw']['initial_identity']['encoder']
    result = {'device': 'cpu', 'forward_passes': 0, 'optimizer_steps': 0,
              'seed': config.seed, 'reconstructed_new_seed1_initial_encoder_sha256': current,
              'canonical_Raw_recorded_initial_encoder_sha256': expected,
              'match': current == expected,
              'scope': 'Current spatial_encoder.py calls ModelBundle.create with this same encoder recipe and seed. Bundle fork_rng seeds construction internally; the encoder is constructed before its world and patch additions. This verifies reconstruction, not a separately saved new-campaign step0 artifact.'}
    (ROOT / 'artifacts/eda/encoder_recipe_audit_v1/initial_encoder_identity.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
