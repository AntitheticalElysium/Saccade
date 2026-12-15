"""Independent CPU-only audit of R48's 384 reader-labelled sleep transitions.

Reads already-open TRAIN data, readers' saved labels, exact replayed mob layouts,
and the historical TRAIN latent_forks store. No encoder/world inference, optimizer,
new simulator fork, or unopened judgement data. Raw HUD pixels are decoded by
exact source-renderer templates, not fitted labels. Output is isolated JSON.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/eda/independent_open_questions_v1'
MASKS = ROOT / 'artifacts/eda/whiteboard/sleep_incidence_masks.pt'
POOL = ROOT / 'artifacts/eda/levers_mamba_long_pools_v1/raw'
LEDGER = ROOT / 'artifacts/experiments/20260929_mamba_integration/long_ledger.jsonl'
WINDOWS = ROOT / 'artifacts/eda/oracle_v1/direct_generator/data/windows.pt'
SUPPORT = ROOT / 'artifacts/craftax_support_v2'
ADJ = [22, 30, 32, 40]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    return torch.load(path, weights_only=False, mmap=True, map_location='cpu')


def counter(items):
    return dict(sorted(collections.Counter(items).items(), key=lambda x: str(x[0])))


def sleep_pixels(frames):
    m = frames[:, :49].astype(np.int16)
    return ((np.abs(m[..., 0] - m[..., 1]).max((1, 2)) <= 2)
            & ((m[..., 2] - m[..., 0]).mean((1, 2)) > 4))


def health_templates():
    # renderer.py:477-507, native block_pixel_size=7. No simulator call.
    from craftax.craftax_classic.constants import load_all_textures
    tex = load_all_textures()[7]
    ans = []
    for health in range(10):
        p = np.zeros((7, 7, 3))
        p[:5, :5] = np.asarray(tex['health_texture'] if health > 0 else tex['smaller_empty_texture'])
        p[2:6, 2:6] *= 1 - np.asarray(tex['number_textures_alpha'][health])
        p[2:6, 2:6] += np.asarray(tex['number_textures'][health])
        ans.append(np.rint(p).astype(np.uint8))
    return np.stack(ans)


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    masks, pool = load(MASKS), load(POOL / 'labels.pt')
    ledger = [json.loads(l) for l in LEDGER.read_text().splitlines()]
    a, h, z = masks['asleep'], masks['health'].float(), masks['zombie_adjacent']
    n, length = a.shape
    assert length == 64 and len(ledger) == n
    drop = h[:, 1:] <= h[:, :-1] - .5
    age, since = torch.zeros(n, length), torch.zeros(n, length)
    run, last = torch.zeros(n), torch.full((n,), -99.)
    for t in range(length):
        run = torch.where(a[:, t], run + 1, torch.zeros_like(run))
        age[:, t] = run
        if t > 0:
            last = torch.where(drop[:, t - 1], torch.full_like(last, float(t)), last)
        since[:, t] = t - last
    selected = (z[:, :-1] & pool['alive'][:, :-1] & pool['alive'][:, 1:]
                & (age[:, :-1] >= 1) & (age[:, :-1] <= 5) & (since[:, :-1] >= 6))
    locations = torch.nonzero(selected).tolist()
    assert len(locations) == 384, 'historical 384 definition changed'
    layouts = np.load(ROOT / 'artifacts/eda/oracle_v1/layouts.npy', mmap_mode='r')
    valid = np.load(ROOT / 'artifacts/eda/oracle_v1/layouts_valid.npy', mmap_mode='r')
    events, by_key = [], collections.defaultdict(list)
    for r, t in locations:
        rec = dict(pool_row=r, local_t=t, episode_id=ledger[r]['episode_id'],
                   absolute_t=ledger[r]['start'] + t, recorded_action=int(pool['actions'][r, t]),
                   terminal_pool_row=ledger[r]['terminal'], reader_sleep_age=int(age[r, t]),
                   reader_since_drop=int(since[r, t]), reader_no_drop_in_row=bool(since[r, t] >= 99),
                   row_starts_reader_asleep=bool(a[r, 0]), reader_health=float(h[r, t]),
                   reader_next_health=float(h[r, t + 1]), reader_drop=bool(drop[r, t]),
                   exact_layout_valid=bool(valid[r]),
                   exact_adjacent_zombie=bool(layouts[r, t, ADJ, 0].any()))
        events.append(rec)
        by_key[(rec['episode_id'], rec['absolute_t'])].append(rec)
    unique = [v[0].copy() for _, v in sorted(by_key.items())]
    by_episode = collections.defaultdict(list)
    for rec in unique:
        by_episode[rec['episode_id']].append(rec)
    # Reproduce the actual PI main samplers without running any learned model.
    windows = load(WINDOWS)
    eligible = collections.defaultdict(list)
    for r, st in windows.tolist():
        eligible[r].append(st)
    occurrence_lookup = {(e['pool_row'], e['local_t']): e for e in events}
    for e in events:
        e['eligible_16frame_windows'] = sum(st <= e['local_t'] < st + 15 for st in eligible[e['pool_row']])
    exposures = {}
    for seed in (20261014, 20261016):
        g = torch.Generator().manual_seed(seed)
        draws = torch.randint(len(windows), (3000, 16), generator=g).flatten()
        hits, keys, episodes_seen = collections.Counter(), set(), set()
        for r, st in windows[draws].tolist():
            for t in range(st, st + 15):
                if (r, t) in occurrence_lookup:
                    e = occurrence_lookup[r, t]
                    hits[(r, t)] += 1
                    keys.add((e['episode_id'], e['absolute_t']))
                    episodes_seen.add(e['episode_id'])
        exposures[str(seed)] = dict(target_occurrence_exposures=sum(hits.values()),
                                   distinct_pool_occurrences=len(hits), distinct_episode_times=len(keys),
                                   episodes=len(episodes_seen), per_pool_occurrence=[list(k) + [v] for k, v in sorted(hits.items())])
    # Exact displayed health from native pixels, full prefix for left-censor checks.
    templates = health_templates()
    manifest = json.loads((SUPPORT / 'manifest.json').read_text())
    max_health_template_error = 0
    for k, (eid, recs) in enumerate(sorted(by_episode.items())):
        _, _, shard, slot = eid.split(':')
        shard, slot = int(shard), int(slot)
        payload = load(SUPPORT / manifest['shards'][shard]['file'])
        fields = payload['episodes'][slot]
        assert fields['episode_id'] == eid and fields['split'] == 'train'
        obs = fields['observations']
        end = max(e['absolute_t'] for e in recs) + 2
        hud = obs[:end, 49:56, :7].numpy()
        dist = np.abs(hud.astype(np.int16)[:, None] - templates.astype(np.int16)[None]).sum((2, 3, 4))
        hp = dist.argmin(1)
        max_health_template_error = max(max_health_template_error, int(dist.min(1).max()))
        assert not dist.min(1).any(), 'health template decoding is not exact'
        # Pixel sleep rule is the historical source-derived colour test; it is
        # independently measured here but not called a simulator sleep flag.
        asleep = np.zeros(end, bool)
        for start in range(0, end, 64):
            asleep[start:start + 64] = sleep_pixels(obs[start:min(start + 64, end)].numpy())
        exact_age, exact_since = np.zeros(end, int), np.zeros(end, int)
        rrun, ldrop = 0, None
        for t in range(end):
            rrun = rrun + 1 if asleep[t] else 0
            if t and hp[t] < hp[t - 1]:
                ldrop = t
            exact_age[t] = rrun
            exact_since[t] = t - ldrop if ldrop is not None else -1
        for rec in recs:
            t = rec['absolute_t']
            assert int(fields['actions_taken'][t]) == rec['recorded_action']
            rec.update(pixel_sleep=bool(asleep[t]), pixel_sleep_age=int(exact_age[t]),
                       displayed_health=int(hp[t]), displayed_next_health=int(hp[t + 1]),
                       displayed_health_change=int(hp[t + 1]) - int(hp[t]),
                       prefix_frames_since_displayed_drop=int(exact_since[t]),
                       observed_frame_sha256=hashlib.sha256(obs[t].numpy().tobytes()).hexdigest(),
                       epsilon=float(fields['epsilon']))
            for occurrence in by_key[(eid, t)]:
                occurrence.update({key: rec[key] for key in ('pixel_sleep', 'pixel_sleep_age', 'displayed_health',
                    'displayed_next_health', 'displayed_health_change', 'prefix_frames_since_displayed_drop',
                    'observed_frame_sha256', 'epsilon')})
        del payload
        if (k + 1) % 100 == 0:
            print(json.dumps({'raw_episodes_checked': k + 1}), flush=True)
    # Existing historical TRAIN forks only: source script guarantees TRAIN roots.
    target_keys = {(e['episode_id'], e['absolute_t']) for e in unique}
    target_eids = set(by_episode)
    fork_exact, fork_episode, total_forks = [], [], 0
    for path in sorted((ROOT / 'artifacts/eda/latent_forks').glob('shard-*.pt')):
        for f in load(path):
            total_forks += 1
            eid = f"support-v2:20270731:{int(f['shard'])}:{int(f['slot'])}"
            if eid not in target_eids:
                continue
            meta = {key: (f[key].tolist() if isinstance(f[key], torch.Tensor) else f[key])
                    for key in ('shard', 'slot', 't', 'sleeping', 'base_health', 'health', 'dead')}
            meta['episode_id'] = eid
            fork_episode.append(meta)
            if (eid, int(f['t'])) in target_keys:
                fork_exact.append(meta)
    def summarize(es):
        return dict(count=len(es), episodes=len({e['episode_id'] for e in es}),
            reader_drops=sum(e['reader_drop'] for e in es),
            exact_layout_adjacent=sum(e['exact_adjacent_zombie'] for e in es),
            pixel_asleep=sum(e['pixel_sleep'] for e in es),
            pixel_sleep_age_1_to_5=sum(1 <= e['pixel_sleep_age'] <= 5 for e in es),
            pixel_asleep_exact_adjacent=sum(e['pixel_sleep'] and e['exact_adjacent_zombie'] for e in es),
            displayed_drops=sum(e['displayed_health_change'] < 0 for e in es),
            displayed_change_histogram=counter(e['displayed_health_change'] for e in es),
            recorded_actions=counter(e['recorded_action'] for e in es),
            epsilon=counter(e['epsilon'] for e in es),
            terminal_pool_rows=sum(e['terminal_pool_row'] for e in es),
            no_reader_drop_in_pool_row=sum(e['reader_no_drop_in_row'] for e in es),
            row_starts_reader_asleep=sum(e['row_starts_reader_asleep'] for e in es),
            exact_prefix_no_displayed_drop=sum(e['prefix_frames_since_displayed_drop'] < 0 for e in es),
            exact_prefix_drop_recent_0_to_5=sum(0 <= e['prefix_frames_since_displayed_drop'] <= 5 for e in es),
            distinct_observed_frame_hashes=len({e['observed_frame_sha256'] for e in es}))
    inputs = [MASKS, POOL / 'labels.pt', POOL / 'manifest.json', LEDGER, WINDOWS,
              SUPPORT / 'manifest.json', ROOT / 'artifacts/eda/oracle_v1/layouts_valid.npy',
              ROOT / 'artifacts/experiments/20261015_whiteboard/sleep_cooldown.py',
              ROOT / 'artifacts/experiments/20261015_whiteboard/sleep_incidence.py', Path(__file__)]
    summary = dict(schema='independent_sleep_coverage_v1', created_utc='2026-10-16', cpu_only=True,
        definition='Exact reproduction of sleep_cooldown.py:46-61; all labels there are learned-reader labels.',
        occurrences=summarize(events), unique_episode_time=summarize(unique),
        multiplicity_histogram=counter(len(v) for v in by_key.values()),
        episodes_unique_transition_histogram=counter(collections.Counter(e['episode_id'] for e in unique).values()),
        eligible_bright_16frame_occurrences=sum(e['eligible_16frame_windows'] > 0 for e in events),
        eligible_bright_16frame_episode_times=len({(e['episode_id'], e['absolute_t']) for e in events if e['eligible_16frame_windows']}),
        pi_main_sampler_exposure=exposures, health_template_max_L1_pixel_error=max_health_template_error,
        existing_train_latent_forks=dict(roots=total_forks, exact_root_matches=len(fork_exact),
            same_episode_other_root_matches=len(fork_episode) - len(fork_exact), exact=fork_exact, same_episode=fork_episode),
        limitations=['No simulator attack_cooldown was stored for these pool rows; no ready-zombie count is asserted.',
            'Pixel sleep is a renderer-derived independent check, not direct simulator is_sleeping.',
            'A recorded action while already sleeping is overridden to NOOP by the simulator; this is not awake SLEEP-vs-NOOP support.',
            'Existing fork matching is exhaustive for historical TRAIN latent_forks only; no sealed sets were read.',
            'Coverage and model errors do not by themselves identify a causal effect of behavioural coverage.'],
        inputs_sha256={str(p.relative_to(ROOT)): sha(p) for p in inputs})
    (OUT / 'sleep_coverage_events.json').write_text(json.dumps(events, indent=1) + '\n')
    (OUT / 'sleep_coverage_unique.json').write_text(json.dumps(unique, indent=1) + '\n')
    (OUT / 'sleep_coverage.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({key: summary[key] for key in ('occurrences', 'unique_episode_time',
          'multiplicity_histogram', 'eligible_bright_16frame_occurrences', 'eligible_bright_16frame_episode_times',
          'health_template_max_L1_pixel_error')}), flush=True)


if __name__ == '__main__':
    main()
