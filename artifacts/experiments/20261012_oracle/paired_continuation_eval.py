"""Atomic frozen-protocol sampling for the authorized 3k-to-6k continuation.

Only checkpoint locations and execution provenance differ from paired_eval.
Its model construction, cohort, sampler, precision and sampling function are
called directly. The original 3k artifacts and scientific sources are untouched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ.setdefault('TRITON_F32_DEFAULT', 'ieee')

import torch

import direct_model as M
import direct_train as T
import loss_intervention as L
import paired_analysis as PA
import paired_eval as E
import paired_train as PT

OUT = E.OUT/'continuation'
PREREG = Path(__file__).with_name('PAIRED_CONTINUATION_PREREG.md')
MILESTONES = (4500, 6000)


def verify_origin():
    """Recheck every frozen 3k source/input, rather than trusting tensor shape."""
    saved = torch.load(E.OUT/'training/state.pt', map_location='cpu', weights_only=False, mmap=True)
    contract = json.loads((E.OUT/'training/contract.json').read_text())
    cid = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    assert cid == saved['contract_id'] and saved['update'] == 3000
    record = json.loads((E.OUT/'training/training.json').read_text())
    assert record['completed'] is True and record['update'] == 3000 and record['contract_id'] == cid
    for name, digest in contract['sources_inputs'].items():
        assert L.sha(L.ROOT/name) == digest, f'original source/input drift: {name}'
    for arm in E.ARMS:
        snapshot = torch.load(E.OUT/'training'/f'{arm}_u3000.pt', map_location='cpu', weights_only=False, mmap=True)
        assert snapshot['contract'] == contract and snapshot['contract_id'] == cid
        assert snapshot['update'] == 3000 and snapshot['arm'] == arm
        assert L.restored_equal(snapshot['world'], saved['worlds'][arm]), f'3k endpoint mismatch: {arm}'
    return contract, cid


def verify_snapshot(path, arm, update, original_contract, original_id, origin=False):
    saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    assert saved['arm'] == arm and saved['update'] == update
    contract = saved['contract']
    assert hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest() == saved['contract_id']
    if origin:
        assert contract == original_contract and saved['contract_id'] == original_id
    else:
        assert contract['parent_contract_id'] == original_id
        assert contract['parent_state_sha256'] == L.sha(E.OUT/'training/state.pt')
        assert contract['start_update'] == 3000 and contract['end_update'] == 6000
        assert contract['milestones'] == list(MILESTONES)
        assert all(contract['sources_inputs'][name] == digest
                   for name, digest in original_contract['sources_inputs'].items())
        assert json.loads((OUT/'training/contract.json').read_text()) == contract
    for name, digest in contract['sources_inputs'].items():
        assert L.sha(L.ROOT/name) == digest, f'continuation source/input drift: {name}'
    return saved


def execution_sources():
    files = [Path(__file__), Path(__file__).with_name('paired_continuation_analysis.py'), PREREG,
             Path(E.__file__), Path(M.__file__), Path(T.__file__), Path(PT.__file__),
             Path(PA.__file__), Path(L.TW.__file__)]
    return {str(path.relative_to(L.ROOT)): L.sha(path) for path in files}


@torch.no_grad()
def origin_replay(batch_start=0):
    """Replay an unchanged 3k batch64x4 through the exact continuation executor."""
    original_contract, original_id = verify_origin()
    data, inputs = E.cohort('exploratory')
    assert batch_start % 4 == 0 and 0 <= batch_start < len(data['roots'])
    config = T.settings()
    contract = {'format': 'paired_continuation_origin_replay_v1', 'origin_contract_id': original_id,
                'batch_start': batch_start, 'batch': 4, 'samples': 64, 'inputs': inputs,
                'sources': execution_sources(), 'checkpoint_sha256': {}, 'prediction_sha256': {},
                'seed_rule': '2026101402 + start; unchanged', 'numerical_tolerance': 0}
    errors = {}
    for arm in E.ARMS:
        cp = E.OUT/'training'/f'{arm}_u3000.pt'
        prediction = E.OUT/'eval_exploratory_u3000'/f'pred_{arm}.pt'
        saved = verify_snapshot(cp, arm, 3000, original_contract, original_id, origin=True)
        world = E.model(arm).cuda().eval(); world.load_state_dict(saved['world'])
        context = data['context_tokens'][batch_start:batch_start+4].cuda().float()
        actions = data['actions'][batch_start:batch_start+4].cuda()
        rng = torch.Generator().manual_seed(2026101402+batch_start)
        noises = torch.cat([M.draw_noise((len(context), 16), rng) for _ in range(32)]).cuda()
        pred, ref, _, _ = E.sample(world, context, actions, noises, config)
        repeat, repeat_ref, _, _ = E.sample(world, context, actions, noises[:1], config)
        old = torch.load(prediction, map_location='cpu', weights_only=False, mmap=True)
        errors[arm] = {'prediction_maxabs': float((pred-old['predictions'][batch_start:batch_start+4]).abs().max()),
                       'reference_maxabs': float((ref-old['reference'][batch_start:batch_start+4]).abs().max()),
                       'same_noise_repeat_maxabs': float((repeat[:, 0]-pred[:, 0]).abs().max()),
                       'same_reference_repeat_exact': torch.equal(ref, repeat_ref)}
        assert all(errors[arm][key] == 0 for key in ('prediction_maxabs', 'reference_maxabs', 'same_noise_repeat_maxabs'))
        assert errors[arm]['same_reference_repeat_exact'] is True
        contract['checkpoint_sha256'][arm] = L.sha(cp)
        contract['prediction_sha256'][arm] = L.sha(prediction)
        del world
        torch.cuda.empty_cache()
    evidence = {'contract': contract, 'passed': True, 'errors': errors,
                'scope': 'Exact execution-only replay; no fitting, model selection or scientific artifact modification'}
    path = OUT/'evaluation_execution_validation.json'
    if path.exists():
        assert json.loads(path.read_text()) == evidence, 'origin execution proof drift'
    else:
        L.atomic(evidence, path, True)
    print(json.dumps({'stage': 'paired_continuation_origin_replay', 'passed': True, 'errors': errors,
                      'path': str(path)}), flush=True)
    return evidence


@torch.no_grad()
def export(updates, limit_batches=None):
    assert all(update in MILESTONES for update in updates), 'only descriptive4500 and final6000'
    assert len(set(updates)) == len(updates)
    original_contract, original_id = verify_origin()
    config = T.settings()
    data, inputs = E.cohort('exploratory')
    for update in updates:
        directory = OUT/f'eval_exploratory_u{update:04d}'
        directory.mkdir(parents=True, exist_ok=True)
        for arm in E.ARMS:
            checkpoint = OUT/'training'/f'{arm}_u{update:04d}.pt'
            saved = verify_snapshot(checkpoint, arm, update, original_contract, original_id)
            world = E.model(arm).cuda().eval(); world.load_state_dict(saved['world'])
            contract = {'format': 'paired_continuation_samples_v1',
                        'training_contract_id': saved['contract_id'], 'parent_contract_id': original_id,
                        'checkpoint_sha256': L.sha(checkpoint), 'cohort': 'exploratory', 'update': update,
                        'arm': arm, 'samples': 64, 'batch': 4, 'inputs': inputs,
                        'seed_rule': '2026101402 + start; identical across arms/milestones and original3k',
                        'sources': execution_sources(), 'prediction_function': 'unchanged paired_eval.sample',
                        'fresh_collection_allowed': False, 'endpoint_role': 'descriptive' if update == 4500 else 'final'}
            cid = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
            cp = directory/f'{arm}_contract.json'
            if cp.exists():
                assert json.loads(cp.read_text()) == contract, 'evaluation contract drift'
            else:
                L.atomic(contract, cp, True)
            rows = []
            for index, start in enumerate(range(0, len(data['roots']), 4)):
                path = directory/'batches'/f'{arm}_{start:04d}.pt'
                if path.exists():
                    row = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
                    assert row['contract_id'] == cid and row['start'] == start
                    assert row['predictions'].shape == (min(4, len(data['roots'])-start), 64, 81, 192)
                    assert torch.isfinite(row['predictions']).all() and row['noise_replay_maxabs'] == 0
                else:
                    context = data['context_tokens'][start:start+4].cuda().float()
                    actions = data['actions'][start:start+4].cuda()
                    rng = torch.Generator().manual_seed(2026101402+start)
                    noises = torch.cat([M.draw_noise((len(context), 16), rng) for _ in range(32)]).cuda()
                    torch.cuda.reset_peak_memory_stats()
                    pred, ref, bs, hs = E.sample(world, context, actions, noises, config)
                    repeat, ref_repeat, _, _ = E.sample(world, context, actions, noises[:1], config)
                    error = float((repeat[:, 0]-pred[:, 0]).abs().max())
                    assert error == 0 and torch.equal(ref, ref_repeat), 'sample replay mismatch'
                    row = {'contract_id': cid, 'start': start, 'predictions': pred, 'reference': ref,
                           'noise_replay_maxabs': error, 'backbone_seconds': bs, 'head_seconds': hs,
                           'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30}
                    L.atomic(row, path)
                rows.append(row)
                print(json.dumps({'stage': 'paired_continuation_sample', 'update': update, 'arm': arm,
                                  'completed_roots': start+len(row['predictions']), 'total': len(data['roots'])}), flush=True)
                if limit_batches and index+1 >= limit_batches:
                    del world
                    torch.cuda.empty_cache()
                    return
            payload = {'contract_id': cid, 'contract': contract, 'arm': arm, 'update': update,
                       'roots': data['roots'], 'predictions': torch.cat([row['predictions'] for row in rows]),
                       'reference': torch.cat([row['reference'] for row in rows]),
                       'noise_replay_maxabs': max(row['noise_replay_maxabs'] for row in rows),
                       'costs': [{'roots': len(row['predictions']), 'backbone_seconds': row['backbone_seconds'],
                                  'head_seconds': row['head_seconds'],
                                  'cumulative_head_seconds': {str(n): sum(row['head_seconds'][:n]) for n in (1, 2, 16, 64)},
                                  'peak_allocated_gib': row['peak_allocated_gib']} for row in rows]}
            destination = directory/f'pred_{arm}.pt'
            if destination.exists():
                old = torch.load(destination, map_location='cpu', weights_only=False, mmap=True)
                assert old['contract'] == payload['contract'] and old['contract_id'] == cid
                assert torch.equal(old['predictions'], payload['predictions']) and torch.equal(old['reference'], payload['reference'])
            else:
                L.atomic(payload, destination)
            del world
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--updates', type=int, nargs='+', default=[4500, 6000])
    parser.add_argument('--limit-batches', type=int)
    parser.add_argument('--verify-origin', action='store_true')
    parser.add_argument('--batch-start', type=int, default=0)
    args = parser.parse_args()
    if args.verify_origin:
        assert args.updates == [4500, 6000] or args.updates == [3000], 'origin replay has no scientific checkpoint selection'
        origin_replay(args.batch_start)
    else:
        export(args.updates, args.limit_batches)


if __name__ == '__main__':
    main()
