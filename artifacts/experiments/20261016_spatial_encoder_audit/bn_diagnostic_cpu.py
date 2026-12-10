"""Isolated, no-gradient CPU BatchNorm sensitivity audit of the frozen R56 2k checkpoint.

No production models, readers, or running statistics are saved/modified. Use one
actual JointSampler batch (128 windows, four frames each) from the declared TRAIN
corpus and compare a copied patch projector in train/eval mode. CPU float32 and
CPU bf16 are diagnostics; they are not claims about bitwise CUDA equivalence.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['EVAL_DEVICE'] = 'cpu'
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'artifacts/experiments/20261016_spatial_encoder'))
import spatial_eval as EV
import spatial_encoder as SE
from d4mj.config import load_recipe
from d4mj.data import EpisodeCorpus, JointSampler, load_episodes


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def health(probes, states):
    return EV.apply(probes['hud'], states[:, 63:].reshape(len(states), -1))[:, 0] * 9


def predict(predictor, states, actions, autocast):
    window = states.view(-1, 4, 81, 192)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        candidates, logits = predictor(window[:, 1], window[:, 2], actions[:, 2])
    candidates, probabilities = candidates.float(), logits.float().softmax(-1)
    target = window[:, 3].float()
    expected = (candidates * probabilities[..., None]).sum(-2)
    return expected, {
        'expected_target_mse': float((expected - target).square().mean()),
        'best_head_target_mse': float((candidates - target[:, :, None]).square().mean(-1).amin(-1).mean()),
    }


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    ckpt = ROOT / 'artifacts/eda/spatial_encoder_v1/mop_sig_s1/step-002000.pt'
    probe_path = ROOT / 'artifacts/eda/spatial_encoder_v1/probes_mop_sig2000.pt'
    config = load_recipe(SE.RECIPE)
    # Load existing mmap corpus without expensive full shard rehashing. The same
    # metadata and exact JointSampler code as training determine the draw.
    parts = [load_episodes(path, verify=False) for path in SE.CORPUS]
    corpus = EpisodeCorpus(episode for part in parts for episode in part)
    sampler = JointSampler(corpus, config, torch.Generator().manual_seed(config.seed + 1))
    batch = sampler.sample()
    frames = batch.frames.flatten(0, 1)
    encoder = EV.PatchState('spatial:' + str(ckpt))
    state = torch.load(ckpt, map_location='cpu', weights_only=False)
    predictor = SE.PatchPredictor(4).eval()
    predictor.load_state_dict(state['predictor'])
    probes = torch.load(probe_path, map_location='cpu', weights_only=False)
    original_projector = copy.deepcopy(encoder.proj.state_dict())
    results = {
        'checkpoint': str(ckpt.relative_to(ROOT)), 'checkpoint_sha256': digest(ckpt),
        'probes': str(probe_path.relative_to(ROOT)), 'probes_sha256': digest(probe_path),
        'source_manifests': {str(path.relative_to(ROOT)): digest(path / 'manifest.json') for path in SE.CORPUS},
        'seed': config.seed, 'sampler_seed': config.seed + 1,
        'batch_index': 0, 'batch_shape': list(batch.frames.shape),
        'projector_bn_population': len(frames) * 81, 'device': 'cpu', 'threads': torch.get_num_threads(),
        'note': 'One representative TRAIN sampler draw; no gradients, optimization, recalibration, GPU, or production writes. Corpus mmap shard verification skipped. CPU bf16 is not bitwise CUDA bf16.',
        'episode_ids': list(batch.episode_ids), 'starts': batch.starts.tolist(),
        'modes': {},
    }
    for mode, bf16 in [('float32', False), ('cpu_bfloat16', True)]:
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            tokens = torch.cat([encoder.enc._hidden(frames[i:i + 64, None])[2] for i in range(0, len(frames), 64)])
            flat = tokens.reshape(-1, 192)
            linear = encoder.proj[0](flat)
            evaluation = encoder.proj(flat).view(-1, 81, 192).float()
            train_projector = copy.deepcopy(encoder.proj).train()
            training = train_projector(flat).view_as(evaluation).float()
        bn = encoder.proj[1]
        expected_e, error_e = predict(predictor, evaluation, batch.actions, bf16)
        expected_t, error_t = predict(predictor, training, batch.actions, bf16)
        delta = evaluation - training
        h_e, h_t = health(probes, evaluation), health(probes, training)
        reads = {}
        for name in ('zombie', 'cow'):
            scores_e = EV.apply(probes[name], evaluation[:, :63].reshape(-1, 192))[:, 0]
            scores_t = EV.apply(probes[name], training[:, :63].reshape(-1, 192))[:, 0]
            threshold = probes[name + '_threshold']
            reads[name + '_decision_disagreement'] = float(((scores_e > threshold) != (scores_t > threshold)).float().mean())
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            single = encoder.proj(flat[:81]).float()
        results['modes'][mode] = {
            'bn_num_batches_tracked': int(bn.num_batches_tracked),
            'bn_running_std_mean': float(bn.running_var.sqrt().mean()),
            'batch_std_mean': float(linear.float().var(0, unbiased=False).sqrt().mean()),
            'bn_normalized_mean_shift_rms': float(((linear.float().mean(0) - bn.running_mean) / (bn.running_var + bn.eps).sqrt()).square().mean().sqrt()),
            'state_rms_eval': float(evaluation.square().mean().sqrt()),
            'state_rms_train': float(training.square().mean().sqrt()),
            'train_eval_rms': float(delta.square().mean().sqrt()),
            'relative_train_eval_rms': float(delta.square().mean().sqrt() / training.square().mean().sqrt()),
            'health_abs_shown_shift_mean': float((h_e - h_t).abs().mean()),
            'predictor_eval': error_e, 'predictor_train_bn': error_t,
            'expected_output_stage_change_rms': float((expected_e - expected_t).square().mean().sqrt()),
            'eval_projector_single_frame_vs_batch_max': float((single - evaluation[0]).abs().max()),
            **reads,
        }
        print(json.dumps({mode: results['modes'][mode]}), flush=True)
    assert all(torch.equal(value, encoder.proj.state_dict()[key]) for key, value in original_projector.items())
    results['original_projector_state_unchanged'] = True
    out = ROOT / 'artifacts/eda/spatial_encoder_audit_v1/bn_diagnostic.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
