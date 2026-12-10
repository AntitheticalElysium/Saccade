"""Frozen criteria and both-reader semantic curves for the bounded continuation.

Numerical margins, readers, metrics, cohort and bootstrap/shuffle seeds are
inherited. Only the prespecified endpoint changes from 3000 to 6000; 4500 is
descriptive. Endpoint summaries never authorize fresh collection or more runs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import numpy as np
import torch

import direct_analysis as A
import direct_coherence as C
import direct_joint_shuffle as J
import paired_analysis as PA
import paired_resume_analysis as R

ROOT = A.ROOT
OUT = PA.OUT/'continuation'
CRITERIA = OUT/'criteria.json'
ORIGINAL_CRITERIA = PA.OUT/'criteria.json'
PREREG = Path(__file__).with_name('PAIRED_CONTINUATION_PREREG.md')
UPDATES = (4500, 6000)


def frozen_json_write(value, path):
    if Path(path).exists():
        assert json.loads(Path(path).read_text()) == value, f'continuation evidence drift: {path}'
    else:
        A.atomic(value, path)


def prepare_criteria():
    original = PA.verify_criteria(ORIGINAL_CRITERIA)
    assert original['primary_checkpoint'] == 3000
    criteria = {key: value for key, value in original.items() if key != 'criteria_id'}
    criteria.update({'format': 'paired_continuation_frozen_criteria_v1', 'primary_checkpoint': 6000,
                     'original_criteria_id': original['criteria_id'],
                     'original_criteria_sha256': A.sha(ORIGINAL_CRITERIA),
                     'descriptive_checkpoints': [4500], 'origin_checkpoint': 3000,
                     'automatic_fresh_collection': False, 'automatic_budget_extension': False,
                     'continuation_scope': 'unchanged matched prefix continued once to6000;4500descriptive;3knegative preserved'})
    files = [Path(__file__), Path(__file__).with_name('paired_continuation_eval.py'), PREREG,
             ORIGINAL_CRITERIA, Path(R.__file__), Path(J.__file__),
             PA.OUT/'evaluation_resume_compatibility.json', PA.OUT/'eval_exploratory_u3000/analysis.json']
    criteria['sources'] = {**original['sources'], **{str(path.relative_to(ROOT)): A.sha(path) for path in files}}
    criteria['criteria_id'] = hashlib.sha256(json.dumps(criteria, sort_keys=True).encode()).hexdigest()
    # Added provenance/endpoint fields have no effect on the frozen numerical
    # conditions. Prove every inherited field besides endpoint/format/sources.
    for key, value in original.items():
        if key not in ('criteria_id', 'format', 'primary_checkpoint', 'sources'):
            assert criteria[key] == value, f'inherited criterion changed: {key}'
    frozen_json_write(criteria, CRITERIA)
    print(json.dumps({'stage': 'paired_continuation_criteria', 'criteria_id': criteria['criteria_id'],
                      'original_criteria_id': original['criteria_id'], 'path': str(CRITERIA)}), flush=True)
    return criteria


def verify_execution():
    path = OUT/'evaluation_execution_validation.json'
    proof = json.loads(path.read_text())
    assert proof['passed'] is True
    assert proof['contract']['numerical_tolerance'] == 0
    for name, digest in proof['contract']['sources'].items():
        assert A.sha(ROOT/name) == digest, f'origin execution proof source drift: {name}'
    for arm, errors in proof['errors'].items():
        assert arm in PA.ARMS
        assert all(errors[key] == 0 for key in ('prediction_maxabs', 'reference_maxabs', 'same_noise_repeat_maxabs'))
        assert errors['same_reference_repeat_exact'] is True
        assert proof['contract']['checkpoint_sha256'][arm] == A.sha(PA.OUT/'training'/f'{arm}_u3000.pt')
        assert proof['contract']['prediction_sha256'][arm] == A.sha(PA.OUT/'eval_exploratory_u3000'/f'pred_{arm}.pt')
    assert set(proof['errors']) == set(PA.ARMS)
    inherited = json.loads((PA.OUT/'evaluation_resume_compatibility.json').read_text())
    assert inherited['full_initial_report_exact'] is True and inherited['numerical_mismatch_count'] == 0
    for name, digest in inherited['contract']['sources_inputs'].items():
        assert A.sha(ROOT/name) == digest, f'inherited metadata proof drift: {name}'
    return A.sha(path)


def analyze_frozen(directory):
    """Call the complete unchanged evaluator with metadata-only JSON correction."""
    original = C.analyze

    def normalize_metadata(*args, **kwargs):
        report = original(*args, **kwargs)
        for field in R.FIELDS:
            assert isinstance(report[field], (tuple, list)), field
            before = tuple(report[field])
            report[field] = list(report[field])
            assert tuple(report[field]) == before
        return report

    C.analyze = normalize_metadata
    try:
        return PA.analyze(directory, criteria_path=CRITERIA)
    finally:
        C.analyze = original


def eligible_units(report, bundle):
    units = [unit for unit in report['arms']['paired']['source_units'] if unit['primary'] and unit['reader_clean']]
    units = [unit for unit in units if len(C._event(bundle['fan_layout'][unit['root']], unit['points'], unit['kind']).unique()) >= 2]
    assert len({unit['root'] for unit in units}) == len(units), 'one frozen isolated source per root'
    return units


def dependence(predictions, units, bundle, bank, head):
    """Same128 permutations and source-order RNG as the completed3kdiagnostic."""
    decoded = C.decode(predictions, bank, head)['mob']
    groups = A.clusters([bundle['roots'][unit['root']] for unit in units])
    result = {}
    for reader, flags in decoded.items():
        original, shuffled, details = [], [], []
        for order, unit in enumerate(units):
            local = flags[unit['root'], :, unit['points'], unit['kind']]
            actual = J.stats(local)
            rng = torch.Generator().manual_seed(2026101403+order)
            draws = []
            for _ in range(128):
                permuted = J.permuted(local, rng)
                assert torch.equal(local.sum(0), permuted.sum(0)), 'shuffle changed a marginal'
                draws.append(J.stats(permuted))
            altered = J.means(draws)
            original.append(actual['valid_outcome_probability'])
            shuffled.append(altered['valid_outcome_probability'])
            details.append({'unit': unit, 'actual': actual, 'shuffled_mean': altered})
        difference = A.subtract(original, shuffled)
        result[reader] = {'actual': original, 'shuffled': shuffled, 'difference': difference,
                          'interval': A.interval(difference, groups), 'source_details': details,
                          'repetitions': 128, 'seed_rule': '2026101403 + frozen_source_order',
                          'scope': 'Exactly-one occupancy dependence; camera registration remains binding in physical metrics'}
    return result


REPORT_METRICS = {
    'absent': 'primary_clean_absent_fraction',
    'multiple': 'primary_clean_multiple_destination_fraction',
    'duplicate': 'primary_clean_source_and_other_destination_fraction',
    'camera_mismatch': 'primary_clean_camera_mismatch_fraction',
    'valid_outcome_diversity': 'primary_clean_valid_outcome_effective_diversity',
    'distinct_valid_outcomes': 'primary_clean_distinct_valid_outcomes',
    'joint_event_brier': 'primary_clean_registered_event_brier_truth',
    'joint_energy': 'scored_joint_occupancy_energy_reader_reference',
}


def readings(report, bundle):
    groups = A.clusters(bundle['roots'])
    result = {}
    for arm in PA.ARMS:
        result[arm] = {}
        for reader in ('real', 'bank'):
            rows = report['arms'][arm]['raw_per_root'][reader]
            values = {name: rows[key] for name, key in REPORT_METRICS.items()}
            for name in ('valid', 'valid_move', 'cow_valid_move', 'cow_registered_event_brier'):
                values[name] = report['source_metrics'][arm][reader]['raw_per_root'][name]
            result[arm][reader] = {'raw_per_root': values,
                                    'intervals': {name: A.interval(row, groups) for name, row in values.items()},
                                    'source_details': report['source_metrics'][arm][reader]['source_details']}
    return result


def verify_payload(directory, update):
    # Importing the GPU executor here does not execute a model. Its complete
    # parent/continuation lineage verification is shared instead of reimplemented.
    import paired_continuation_eval as E
    original, origin_id = E.verify_origin()
    for arm in PA.ARMS:
        cp = OUT/'training'/f'{arm}_u{update:04d}.pt'
        saved = E.verify_snapshot(cp, arm, update, original, origin_id)
        payload = A.load(directory/f'pred_{arm}.pt')
        assert payload['contract']['training_contract_id'] == saved['contract_id']
        assert payload['contract']['checkpoint_sha256'] == A.sha(cp)
        assert payload['contract']['samples'] == 64 and payload['contract']['batch'] == 4
        assert payload['contract']['cohort'] == 'exploratory'
        assert payload['contract']['fresh_collection_allowed'] is False
        assert payload['contract']['seed_rule'] == '2026101402 + start; identical across arms/milestones and original3k'
        assert payload['arm'] == arm and payload['update'] == update


def analyze(update):
    assert update in UPDATES
    torch.set_num_threads(4)
    criteria = PA.verify_criteria(CRITERIA)
    assert criteria['primary_checkpoint'] == 6000 and criteria['descriptive_checkpoints'] == [4500]
    proof_hash = verify_execution()
    bundle = A.exploratory_bundle()
    directory = OUT/f'eval_exploratory_u{update:04d}'
    verify_payload(directory, update)
    report = analyze_frozen(directory)
    # The frozen reference units are defined from real futures before training,
    # and must be identical at every checkpoint. No generated sample filtering.
    origin_path = PA.OUT/'eval_exploratory_u3000/analysis.json'
    origin = json.loads(origin_path.read_text())
    units = eligible_units(origin, bundle)
    assert eligible_units(report, bundle) == units
    bank, head = A.load(A.BANK), A.load(A.REAL)['heads']['real']
    stages = {3000: (origin, PA.OUT/'eval_exploratory_u3000')}
    if update == 6000:
        mid = OUT/'eval_exploratory_u4500'
        assert (mid/'analysis.json').is_file(), '4500descriptive evaluation must precede6000'
        stages[4500] = (json.loads((mid/'analysis.json').read_text()), mid)
    stages[update] = (report, directory)
    values, shuffled, stage_hashes = {}, {}, {}
    for milestone, (record, path) in stages.items():
        assert eligible_units(record, bundle) == units
        values[str(milestone)] = readings(record, bundle)
        shuffled[str(milestone)] = {}
        stage_hashes[str(milestone)] = {'analysis': A.sha(path/'analysis.json')}
        for arm in PA.ARMS:
            payload = A.load(path/f'pred_{arm}.pt')
            assert payload['roots'] == bundle['roots'] and payload['update'] == milestone
            stage_hashes[str(milestone)][arm] = A.sha(path/f'pred_{arm}.pt')
            shuffled[str(milestone)][arm] = dependence(payload['predictions'], units, bundle, bank, head)
    groups = A.clusters(bundle['roots'])
    source_groups = A.clusters([bundle['roots'][unit['root']] for unit in units])
    temporal = {}
    for earlier in stages:
        if earlier == update:
            continue
        key = f'{earlier}_to_{update}'
        temporal[key] = {}
        for arm in PA.ARMS:
            temporal[key][arm] = {}
            for reader in ('real', 'bank'):
                before, after = values[str(earlier)][arm][reader], values[str(update)][arm][reader]
                contrasts = {name: {'raw_per_root': A.subtract(row, before['raw_per_root'][name]),
                                    'interval': A.interval(A.subtract(row, before['raw_per_root'][name]), groups)}
                             for name, row in after['raw_per_root'].items()}
                dep = A.subtract(shuffled[str(update)][arm][reader]['difference'],
                                 shuffled[str(earlier)][arm][reader]['difference'])
                contrasts['dependence_contribution'] = {'raw_per_source': dep, 'interval': A.interval(dep, source_groups)}
                temporal[key][arm][reader] = contrasts
    matched_dependence = {}
    for milestone in stages:
        matched_dependence[str(milestone)] = {}
        for reader in ('real', 'bank'):
            diff = A.subtract(shuffled[str(milestone)]['paired'][reader]['difference'],
                              shuffled[str(milestone)]['direct'][reader]['difference'])
            matched_dependence[str(milestone)][reader] = {'raw_per_source': diff, 'interval': A.interval(diff, source_groups)}
    result = {'format': 'paired_bounded_continuation_semantic_summary_v1', 'update': update,
              'endpoint_role': 'descriptive' if update == 4500 else 'final',
              'criteria_id': criteria['criteria_id'], 'criteria_sha256': A.sha(CRITERIA),
              'original_criteria_id': criteria['original_criteria_id'],
              'original_3k_verdict': origin['verdict'], 'original_3k_analysis_sha256': A.sha(origin_path),
              'frozen_evaluator_verdict': report['verdict'], 'checks': report['checks'],
              'meets_original_coherence_conditions': all(report['checks'].values()) if update == 6000 else None,
              'fresh_confirmation_authorized': False, 'training_extension_authorized': False,
              'source_units': units, 'stage_hashes': stage_hashes, 'execution_validation_sha256': proof_hash,
              'readings': values, 'dependence': shuffled, 'matched_dependence': matched_dependence,
              'temporal_contrasts': temporal,
              'scope': 'Same104exploratory roots and14strictsources,64generateddraws;4500descriptive;6000fixed endpoint',
              'limitations': ['One training seed; no fresh confirmation',
                              'Source-root clustering, not64independent generated-root observations',
                              'Validity, movement and distribution criteria remain joint; no score-only success',
                              'Entering-cell normalization remains unchanged and separately diagnosed',
                              'Temporal intervals describe learning curves; they do not establish convergence']}
    destination = OUT/f'summary_u{update:04d}.json'
    frozen_json_write(result, destination)
    print(json.dumps({'stage': 'paired_continuation_analysis', 'update': update,
                      'verdict': result['frozen_evaluator_verdict'], 'checks': result['checks'],
                      'path': str(destination), 'fresh_collection': False}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare-criteria')
    run = sub.add_parser('analyze'); run.add_argument('--updates', type=int, nargs='+', default=[4500, 6000])
    args = parser.parse_args()
    if args.command == 'prepare-criteria':
        prepare_criteria()
    else:
        assert args.updates == sorted(set(args.updates)), 'analyze4500 before6000 without repetitions'
        for update in args.updates:
            analyze(update)


if __name__ == '__main__':
    main()
